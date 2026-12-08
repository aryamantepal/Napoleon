import pytest
from stubs import PickLegal, ReactPlayer, chat_server
from test_continual import Stub

from napoleon import harness as hx
from napoleon.agents import ContinualAgent, DirectAgent, ReActAgent, VoyagerAgent
from napoleon.agents.factory import make_agent
from napoleon.cli import main
from napoleon.env import CivEnv
from napoleon.fake import FakeCivGame
from napoleon.llm import ScriptedClient
from napoleon.recording import load_run
from napoleon.refiner import Schedule
from napoleon.stance import STANCE_NAMES, STANCES, stance_text
from napoleon.sweep import Cell, collect_runs, run_sweep, summarize, write_report

AGGRESSIVE = STANCES["aggressive"]


@pytest.fixture
def snap():
    return CivEnv(FakeCivGame(max_turns=20)).reset(seed=0)


def test_stances_are_short_and_none_is_empty():
    assert STANCE_NAMES == ("none", "aggressive", "science", "expansion")
    assert stance_text("none") == ""
    for name in STANCE_NAMES[1:]:
        assert 3 <= len(stance_text(name).splitlines()) <= 5
    with pytest.raises(ValueError, match="unknown stance"):
        stance_text("pacifist")


@pytest.mark.parametrize(
    ("agent_cls", "player"), [(DirectAgent, PickLegal), (VoyagerAgent, PickLegal)]
)
def test_stance_reaches_the_system_prompt(agent_cls, player, snap):
    kw = {"skills_path": None} if agent_cls is VoyagerAgent else {}
    client = ScriptedClient(player())
    agent_cls(client, stance="aggressive", **kw).act(snap)
    system = client.calls[0][0]["content"]
    assert system.endswith("# Stance\n" + AGGRESSIVE)
    plain = ScriptedClient(player())
    agent_cls(plain, **kw).act(snap)
    assert "# Stance" not in plain.calls[0][0]["content"]


def test_stance_reaches_react_and_reflexion_base(snap):
    client = ScriptedClient(ReactPlayer())
    ReActAgent(client, stance="science").act(snap)
    assert "# Stance\n" + STANCES["science"] in client.calls[0][0]["content"]
    client = ScriptedClient(ReactPlayer())
    agent = make_agent("reflexion", client, base="react", stance="expansion")
    agent.act(snap)
    assert "# Stance\n" + STANCES["expansion"] in client.calls[0][0]["content"]
    assert agent.config()["stance"] == "expansion"


def test_continual_starts_its_editable_strategy_from_the_stance(snap, tmp_path):
    agent = ContinualAgent(
        ScriptedClient(Stub()),
        harness_dir=tmp_path / "h",
        schedule=Schedule(warmup=1000),
        stance="aggressive",
    )
    agent.reset(0)
    assert AGGRESSIVE in agent.h.prompt and hx.DEFAULT_PROMPT in agent.h.prompt
    assert agent.config()["stance"] == "aggressive"
    agent.act(snap)
    system = agent.client.calls[0][0]["content"]
    assert "# Strategy (editable)" in system and AGGRESSIVE in system
    assert (tmp_path / "h" / "prompt_evolution" / "gen-000.md").read_text() == agent.h.prompt
    plain = ContinualAgent(ScriptedClient(Stub()), harness_dir=tmp_path / "p")
    plain.reset(0)
    assert plain.h.prompt == hx.DEFAULT_PROMPT and plain.config()["stance"] == "none"


@pytest.mark.parametrize("name", ["direct", "react", "voyager", "continual", "reflexion"])
def test_every_llm_agent_records_and_validates_its_stance(name):
    agent = make_agent(name, ScriptedClient(PickLegal()), stance="science")
    assert agent.config()["stance"] == "science"
    assert make_agent(name, ScriptedClient(PickLegal())).config()["stance"] == "none"
    with pytest.raises(ValueError, match="unknown stance"):
        make_agent(name, ScriptedClient(PickLegal()), stance="pacifist")


def factory_for(seen):
    def factory(cell: Cell):
        seen.append((cell.agent, cell.stance, cell.stem))
        return make_agent(cell.agent, ScriptedClient(PickLegal()), stance=cell.stance)

    return factory


def test_sweep_splits_by_stance_and_old_runs_read_as_none(tmp_path):
    seen = []
    run_sweep(
        ["direct", "greedy"], ["default"], [0], tmp_path, factory_for(seen), turns=4,
        stances=["none", "aggressive"],
    )  # fmt: skip
    assert sorted(seen) == [
        ("direct", "aggressive", "default-seed0-stance-aggressive"),
        ("direct", "none", "default-seed0"),
        ("greedy", "none", "default-seed0"),
    ]
    assert (tmp_path / "direct" / "default-seed0-stance-aggressive.jsonl").exists()
    rows = collect_runs(tmp_path)
    assert [(r.agent, r.stance) for r in rows] == [
        ("direct", "aggressive"),
        ("direct", "none"),
        ("greedy", "none"),
    ]  # greedy's header has no stance: it reads as none
    assert [(r["agent"], r["stance"]) for r in summarize(rows)] == [
        ("direct", "aggressive"),
        ("direct", "none"),
        ("greedy", "none"),
    ]
    summary, out = write_report(tmp_path)
    assert "stance" in (out / "runs.csv").read_text().splitlines()[0]
    md = (out / "summary.md").read_text()
    assert "| direct | 0 | yes | aggressive | no | 0 | no | default |" in md


def test_cli_run_and_sweep_take_stance(tmp_path, capsys):
    with chat_server(PickLegal()) as (url, seen):
        out = tmp_path / "x.jsonl"
        code = main(
            ["run", "--agent", "direct", "--turns", "3", "--stance", "aggressive",
             "--base-url", url, "--out", str(out)]
        )  # fmt: skip
        assert code == 0
        assert AGGRESSIVE in seen[0]["messages"][0]["content"]
        assert load_run(out).header.config["stance"] == "aggressive"
        sweep = tmp_path / "sw"
        code = main(
            ["sweep", "--agents", "direct", "--scenarios", "default", "--seeds", "0",
             "--turns", "3", "--stances", "none", "science", "--base-url", url,
             "--out", str(sweep)]
        )  # fmt: skip
    assert code == 0
    printed = capsys.readouterr().out
    assert "| direct | 0 | yes | none |" in printed and "| direct | 0 | yes | science |" in printed
    with pytest.raises(SystemExit):
        main(["run", "--agent", "direct", "--stance", "pacifist"])
