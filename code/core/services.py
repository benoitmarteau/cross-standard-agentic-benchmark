"""Per-job ephemeral backends on localhost: PostgreSQL + HAPI FHIR.

The "typical deployment" of each standard: OMOP and RAW served from PostgreSQL, FHIR served from a
HAPI FHIR JPA server (R4) backed by the same Postgres. Everything runs on localhost inside one
SLURM job, is loaded with the cohort, and is torn down at the end — no cross-node networking, no
persistent daemons. Postgres binaries come from the `csdb_pg` conda env; HAPI runs from a prebuilt
apptainer image (containers/hapi.sif).
"""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

import psycopg2

from pathlib import Path

# Directory providing initdb/pg_ctl/postgres/createdb (override with CSDB_PG_BIN)
PG_BIN = os.environ.get("CSDB_PG_BIN", "/usr/bin")
HAPI_SIF = os.environ.get(
    "CSDB_HAPI_SIF",
    str(Path(__file__).resolve().parents[1] / "containers" / "hapi.sif"))
USER = os.environ.get("USER", "postgres")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class PostgresService:
    """An ephemeral PostgreSQL cluster on localhost (trust auth, TCP on a free port)."""

    def __init__(self, base_dir: str | None = None, port: int | None = None,
                 restore_tar: str | None = None):
        self.datadir = tempfile.mkdtemp(prefix="csdb_pg_", dir=base_dir or os.environ.get("TMPDIR", "/tmp"))
        self.port = port or free_port()
        self.logfile = os.path.join(self.datadir, "pg.log")
        self._started = False
        if restore_tar:   # extract a prebuilt cluster (all DBs preloaded) into datadir
            import tarfile
            with tarfile.open(restore_tar, "r:*") as t:
                t.extractall(self.datadir)

    def _bin(self, name):
        return os.path.join(PG_BIN, name)

    def start(self):
        if not os.path.exists(os.path.join(self.datadir, "PG_VERSION")):  # fresh cluster
            subprocess.run([self._bin("initdb"), "-D", self.datadir, "-U", USER,
                            "--auth=trust", "--no-locale", "-E", "UTF8"],
                           check=True, capture_output=True, text=True)
        opts = f"-p {self.port} -c listen_addresses=127.0.0.1 -c unix_socket_directories={self.datadir}"
        subprocess.run([self._bin("pg_ctl"), "-D", self.datadir, "-l", self.logfile,
                        "-o", opts, "-w", "-t", "120", "start"],
                       check=True, capture_output=True, text=True)
        self._started = True
        return self

    def db_exists(self, name) -> bool:
        con = psycopg2.connect(host="127.0.0.1", port=self.port, dbname="postgres", user=USER)
        try:
            cur = con.cursor()
            cur.execute("SELECT 1 FROM pg_database WHERE datname=%s", [name])
            return cur.fetchone() is not None
        finally:
            con.close()

    def snapshot(self, tar_path):
        """Stop the cluster and tar its datadir contents (a preloaded cluster) for fast restore.

        Uses `tar | pigz` (parallel gzip, all cores) when pigz is on PATH — the datadir is
        multi-GB at 10k+ patients and stdlib tarfile w:gz (single-threaded zlib) was the
        dominant snapshot-build cost. Falls back to stdlib tarfile if pigz is unavailable.
        """
        if self._started:
            subprocess.run([self._bin("pg_ctl"), "-D", self.datadir, "-m", "fast", "stop"],
                           capture_output=True, text=True)
            self._started = False
        os.makedirs(os.path.dirname(tar_path), exist_ok=True)
        members = [n for n in os.listdir(self.datadir) if n != "pg.log"]
        pigz = shutil.which("pigz")
        if pigz:
            # tar (uncompressed, members relative to datadir) piped to parallel gzip
            nproc = os.cpu_count() or 1
            with open(tar_path, "wb") as out:
                tar = subprocess.Popen(["tar", "-cf", "-", "-C", self.datadir, *members],
                                       stdout=subprocess.PIPE)
                gz = subprocess.Popen([pigz, "-p", str(nproc)], stdin=tar.stdout, stdout=out)
                tar.stdout.close()          # let tar receive SIGPIPE if pigz dies
                gz.communicate()
                tar.wait()
                if tar.returncode or gz.returncode:
                    raise RuntimeError(f"snapshot tar|pigz failed (tar={tar.returncode}, pigz={gz.returncode})")
        else:
            import tarfile
            with tarfile.open(tar_path, "w:gz") as t:
                for name in members:
                    t.add(os.path.join(self.datadir, name), arcname=name)
        return tar_path

    def createdb(self, name):
        subprocess.run([self._bin("createdb"), "-h", "127.0.0.1", "-p", str(self.port),
                        "-U", USER, name], check=True, capture_output=True, text=True)

    def dropdb(self, name):
        subprocess.run([self._bin("dropdb"), "-h", "127.0.0.1", "-p", str(self.port),
                        "-U", USER, "--if-exists", name], check=True, capture_output=True, text=True)

    def table_exists(self, dbname, table) -> bool:
        c = self.connect(dbname)
        try:
            cur = c.cursor()
            cur.execute("SELECT to_regclass(%s) IS NOT NULL", (table,))
            return bool(cur.fetchone()[0])
        finally:
            c.close()

    def connect(self, dbname):
        return psycopg2.connect(host="127.0.0.1", port=self.port, dbname=dbname, user=USER)

    def jdbc_url(self, dbname):
        return f"jdbc:postgresql://127.0.0.1:{self.port}/{dbname}"

    def stop(self):
        if self._started:
            subprocess.run([self._bin("pg_ctl"), "-D", self.datadir, "-m", "fast", "stop"],
                           capture_output=True, text=True)
            self._started = False
        shutil.rmtree(self.datadir, ignore_errors=True)


class HapiService:
    """A HAPI FHIR R4 server (apptainer) backed by a Postgres DB, on a free localhost port."""

    def __init__(self, pg: PostgresService, hapi_db: str = "hapi", port: int | None = None,
                 sif: str = HAPI_SIF, init_db: bool = True):
        self.pg = pg
        self.hapi_db = hapi_db
        self.init_db = init_db          # False when restoring a snapshot (db already populated)
        self.port = port or free_port()
        self.sif = sif
        self.proc = None
        # persistent log dir (NOT under pg.datadir, which is removed on teardown)
        logdir = os.environ.get("CSDB_LOG_DIR", "/tmp")
        os.makedirs(logdir, exist_ok=True)
        self.logfile = os.path.join(logdir, f"hapi_{self.port}.log")

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/fhir"

    def start(self, ready_timeout=300):
        if self.init_db and not self.pg.db_exists(self.hapi_db):
            self.pg.createdb(self.hapi_db)
        env = {
            "SERVER_PORT": str(self.port),
            "SPRING_DATASOURCE_URL": self.pg.jdbc_url(self.hapi_db),
            "SPRING_DATASOURCE_USERNAME": USER,
            "SPRING_DATASOURCE_PASSWORD": "",
            "SPRING_DATASOURCE_DRIVERCLASSNAME": "org.postgresql.Driver",
            "SPRING_JPA_PROPERTIES_HIBERNATE_DIALECT": "org.hibernate.dialect.PostgreSQLDialect",
            "HAPI_FHIR_FHIR_VERSION": "R4",
            # cohort load creates resources that reference not-yet-loaded resources (Organization,
            # Medication, Encounter ordering): relax referential integrity so loads don't fail.
            "HAPI_FHIR_ENFORCE_REFERENTIAL_INTEGRITY_ON_WRITE": "false",
            "HAPI_FHIR_ENFORCE_REFERENTIAL_INTEGRITY_ON_DELETE": "false",
            "HAPI_FHIR_ALLOW_EXTERNAL_REFERENCES": "true",
            "JAVA_OPTS": os.environ.get("CSDB_HAPI_JAVA_OPTS", "-Xmx3g"),
        }
        # --pwd /app: the HAPI image's Spring Boot launcher resolves main.war relative to the
        # container workdir (/app); without this apptainer keeps the host CWD and the war isn't found.
        cmd = ["apptainer", "run", "--writable-tmpfs", "--pwd", "/app"]
        for k, v in env.items():
            cmd += ["--env", f"{k}={v}"]
        cmd.append(self.sif)
        logf = open(self.logfile, "w")
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self._wait_ready(ready_timeout)
        return self

    def _wait_ready(self, timeout):
        deadline = time.time() + timeout
        url = f"{self.base_url}/metadata"
        last = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"HAPI exited early (code {self.proc.returncode}); see {self.logfile}")
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception as e:
                last = str(e)
            time.sleep(3)
        raise TimeoutError(f"HAPI not ready in {timeout}s (last: {last}); see {self.logfile}")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass


def default_snapshot_path(subject_ids) -> str:
    from core.db import _cache_key
    from configs.paths import RESULTS
    return str(RESULTS / "server_snapshot" / f"snapshot_{_cache_key(subject_ids)}.tar.gz")


def bring_up(subject_ids, snapshot_tar: str | None = None, need_fhir: bool = True):
    """Bring up the live backends loaded with the cohort. If snapshot_tar exists, RESTORE it
    (postgres cluster with mimic_raw/mimic_omop/hapi preloaded) — ~2 min, no re-ingest; else load fresh.
    Returns (PostgresService, HapiService|None)."""
    from core import loaders
    if snapshot_tar and os.path.exists(snapshot_tar):
        pg = PostgresService(restore_tar=snapshot_tar).start()
        # Guard against a stale snapshot: the OMOP CDM concept arm REQUIRES the vocabulary hierarchy
        # (concept_ancestor + standard_concept). A snapshot frozen before the concept arm was added lacks
        # these, which would silently make omop_cdm invalid. If detected, reload mimic_omop FRESH from the
        # canonical source (the authoritative data the GT was built from) so the served surface always
        # matches the ground truth — loudly, so the stale snapshot gets noticed and rebuilt.
        if pg.db_exists(loaders.OMOP_DB) and not pg.table_exists(loaders.OMOP_DB, "concept_ancestor"):
            print(f"!!! STALE SNAPSHOT {snapshot_tar}: mimic_omop lacks the OMOP vocabulary hierarchy "
                  "(concept_ancestor) — reloading OMOP fresh from canonical source. "
                  "Rebuild the snapshot to avoid this: `python -m sources.scripts.refresh_snapshot_omop`.",
                  flush=True)
            pg.dropdb(loaders.OMOP_DB)
            loaders.load_omop_to_postgres(pg, subject_ids)
        hapi = HapiService(pg, init_db=False).start() if need_fhir else None
        return pg, hapi
    pg = PostgresService().start()
    loaders.load_raw_to_postgres(pg, subject_ids)
    loaders.load_omop_to_postgres(pg, subject_ids)
    hapi = None
    if need_fhir:
        hapi = HapiService(pg).start()
        loaders.load_fhir_to_hapi(hapi.base_url, subject_ids)
    return pg, hapi
