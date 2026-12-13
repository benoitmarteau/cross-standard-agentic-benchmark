"""Agent loop driven by a scripted stub LLM + fake adapter (no GPU, no data)."""
from sources.adapters.base import ExecResult
from core.agent import run_agents_step_synchronous
from gtbuild.questions import Question


def make_q():
    return Question(qid="count_distinct_dx__1", template="count_distinct_dx", tier="L2", subject_id=1,
                    params={}, question_text="How many?", answer_type="numeric", tolerance=0.0)


class FakeAdapter:
    name = "fake"
    query_hint = "provide SQL"

    def schema_prompt(self):
        return "SCHEMA"

    def execute(self, q):
        return ExecResult(True, [{"n": 21}], None, n_rows=1)

    def close(self):
        pass


class QueryThenFinalLLM:
    """Step 0: issue a query. Step >=1: give the final answer."""
    def generate_batch(self, convs):
        out = []
        for c in convs:
            n_assist = sum(1 for m in c if m["role"] == "assistant")
            out.append('{"tool":"query","query":"SELECT COUNT(*) n"}' if n_assist == 0
                       else '{"final_answer":21}')
        return out


class AlwaysQueryLLM:
    def generate_batch(self, convs):
        return ['{"tool":"query","query":"SELECT 1"}'] * len(convs)


def test_query_then_final():
    tr = run_agents_step_synchronous([make_q()], FakeAdapter(), QueryThenFinalLLM(),
                                     "m", "raw", max_steps=6)[0]
    assert tr["n_queries"] == 1
    assert tr["final_answer"] == 21
    assert tr["abstained"] is False
    assert tr["hit_step_cap"] is False
    # one query step + one final step
    assert tr["n_steps"] == 2


class RecordingAlwaysQueryLLM:
    """Always queries (forces the loop to the step cap) and records every conversation seen."""
    def __init__(self):
        self.seen = []

    def generate_batch(self, convs):
        for c in convs:
            self.seen.append([m["role"] for m in c])
        return ['{"tool":"query","query":"SELECT 1"}'] * len(convs)


def test_no_consecutive_same_role_turns():
    """Chat templates (e.g. Gemma) require alternating roles; the forced last step must not
    append a second consecutive user message."""
    llm = RecordingAlwaysQueryLLM()
    run_agents_step_synchronous([make_q()], FakeAdapter(), llm, "m", "raw", max_steps=4)
    for roles in llm.seen:
        for a, b in zip(roles, roles[1:]):
            assert not (a == b == "user"), f"consecutive user turns: {roles}"


def test_hits_step_cap_abstains():
    tr = run_agents_step_synchronous([make_q()], FakeAdapter(), AlwaysQueryLLM(),
                                     "m", "raw", max_steps=3)[0]
    assert tr["abstained"] is True
    assert tr["hit_step_cap"] is True
    assert tr["n_queries"] == 3
