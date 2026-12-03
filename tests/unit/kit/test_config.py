"""The §41 configuration contract and the YAML subset that carries it."""

from __future__ import annotations

import pytest

from jevkit.config import (
    CONFIG_TEMPLATE,
    PROFILES,
    ConfigError,
    ProjectConfig,
    dump_yaml,
    find_config,
    load_config,
    parse_yaml,
    resolve_profile,
    save_config,
    train_config,
)
from jevkit.config.project import CONFIG_FILENAME


def test_parses_the_published_shape():
    payload = parse_yaml(
        """
# a comment
specification: "jevkit/1.0"
project:
  name: enterprise-decision-engine
  offline: true
model:
  backbone: reference-hashing
  checkpoint: null
  max_sequence_length: 256
evaluation:
  suites:
    - banking77
    - clinc150
  split: test
"""
    )
    assert payload["specification"] == "jevkit/1.0"
    assert payload["project"] == {"name": "enterprise-decision-engine", "offline": True}
    assert payload["model"]["checkpoint"] is None
    assert payload["model"]["max_sequence_length"] == 256
    assert payload["evaluation"]["suites"] == ["banking77", "clinc150"]


def test_inline_comments_are_stripped_but_hashes_inside_quotes_survive():
    payload = parse_yaml('name: "a # b"  # trailing\nother: value # comment\n')
    assert payload == {"name": "a # b", "other": "value"}


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("a:\n  b: [1, 2]\n", "flow sequences"),
        ("a: {b: 1}\n", "flow mappings"),
        ("a: &anchor 1\n", "anchors"),
        ("a: *alias\n", "aliases"),
        ("a: |\n  text\n", "literal block scalars"),
        ("a: !!str 1\n", "tags"),
        ("a: 1\na: 2\n", "duplicate key"),
        ("a:\n\tb: 1\n", "tabs"),
        ("- just\n- a list\n", "must be a mapping"),
        ("a: 1\n  b: 2\n", "unexpected indentation"),
        ("a:\n", "has no value"),
        ('a: "unterminated\n', "unterminated"),
    ],
)
def test_unsupported_or_invalid_yaml_is_refused_with_a_reason(text, needle):
    with pytest.raises(ConfigError) as excinfo:
        parse_yaml(text)
    assert needle in str(excinfo.value)


def test_scalars_are_typed():
    payload = parse_yaml(
        'a: 1\nb: -2.5\nc: true\nd: no\ne: null\nf: "007"\ng: plain text\n'
    )
    assert payload["a"] == 1
    assert payload["b"] == -2.5
    assert payload["c"] is True
    assert payload["d"] is False
    assert payload["e"] is None
    # quoted numbers stay strings: a revision like "007" is not the integer 7
    assert payload["f"] == "007"
    assert payload["g"] == "plain text"


def test_round_trip_through_dump():
    original = {
        "name": "claims",
        "offline": True,
        "port": 8080,
        "ratio": 0.5,
        "nothing": None,
        "suites": ["a", "b"],
        "quoted": "1.0",
        "nested": {"deep": {"value": "x"}},
    }
    assert parse_yaml(dump_yaml(original)) == original


def test_template_parses_and_is_honest():
    payload = parse_yaml(CONFIG_TEMPLATE("claims"))
    config = ProjectConfig.from_mapping(payload)
    assert config.project.name == "claims"
    assert config.model.backbone == "reference-hashing"
    assert config.knowledge.enabled is False
    assert config.decision.calibration is True
    assert config.decision.abstention is True
    assert config.acceptance.outbound_network_connections == 0
    notes = " ".join(config.warnings())
    assert "not UltraBERT" in notes


def test_config_round_trips_through_yaml():
    config = ProjectConfig.from_mapping(parse_yaml(CONFIG_TEMPLATE("claims")))
    assert ProjectConfig.from_mapping(parse_yaml(config.to_yaml())) == config


def test_unknown_section_and_unknown_field_are_refused():
    with pytest.raises(ConfigError, match="unknown section"):
        ProjectConfig.from_mapping({"project": {"name": "x"}, "serving": {}})
    with pytest.raises(ConfigError, match="decision.ablstention: unknown field"):
        ProjectConfig.from_mapping({"project": {"name": "x"}, "decision": {"ablstention": True}})


def test_specification_version_must_match():
    with pytest.raises(ConfigError, match="expected 'jevkit/1.0'"):
        ProjectConfig.from_mapping({"specification": "jevkit/0.9", "project": {"name": "x"}})


def test_project_name_is_required():
    with pytest.raises(ConfigError, match="project.name: required"):
        ProjectConfig.from_mapping({"project": {}})
    with pytest.raises(ConfigError, match="project: required"):
        ProjectConfig.from_mapping({})


def test_all_issues_are_reported_together():
    payload = {
        "project": {"name": "x", "offline": "sometimes"},
        "model": {"max_sequence_length": 0},
        "context": {"window_tokens": 128, "overlap_tokens": 999},
    }
    with pytest.raises(ConfigError) as excinfo:
        ProjectConfig.from_mapping(payload)
    message = str(excinfo.value)
    assert "project.offline: expected true or false" in message
    assert "model.max_sequence_length: must be >= 8" in message
    assert "context.overlap_tokens: must be smaller" in message


def test_claims_we_cannot_honour_are_refused_not_ignored():
    cases = {
        "arbitrary_code_execution": ({"calculation": {"arbitrary_code_execution": True}}, "no implementation"),
        "non_deterministic": ({"calculation": {"deterministic": False}}, "deterministic"),
        "no_dependencies": ({"calculation": {"dependency_tracking": False}}, "dependency_tracking"),
        "no_schema": ({"decision": {"enforce_schema": False}}, "schema validity"),
        "no_precedence": ({"decision": {"policy_precedence": False}}, "core safety property"),
        "no_calibration": ({"decision": {"calibration": False}}, "calibrated"),
        "no_provenance": ({"knowledge": {"provenance_required": False}}, "source id and version"),
        "network": ({"acceptance": {"outbound_network_connections": 3}}, "zero"),
        "long_gate": ({"acceptance": {"max_duration_minutes": 90}}, "60 minutes"),
        "peft": ({"training": {"method": "lora"}}, "head_only"),
        "head": ({"model": {"decision_head": "token_classifier"}}, "question_conditioned"),
    }
    for name, (section, needle) in cases.items():
        payload = {"project": {"name": "x"}, **section}
        with pytest.raises(ConfigError) as excinfo:
            ProjectConfig.from_mapping(payload)
        assert needle in str(excinfo.value), name


def test_enabling_the_compiler_requires_flagging_it_experimental():
    with pytest.raises(ConfigError, match="experimental"):
        ProjectConfig.from_mapping(
            {"project": {"name": "x"}, "knowledge": {"enabled": True, "experimental": False}}
        )
    config = ProjectConfig.from_mapping(
        {"project": {"name": "x"}, "knowledge": {"enabled": True}}
    )
    assert "not met the SPECS.md §17.2 promotion criteria" in " ".join(config.warnings())


def test_placeholder_checkpoints_are_refused():
    config = ProjectConfig.from_mapping(
        {
            "project": {"name": "x"},
            "model": {"backbone": "ultrabert-150m", "checkpoint": "VERIFY_AND_PIN"},
        }
    )
    with pytest.raises(ConfigError, match="placeholder"):
        config.require_honest_checkpoint()
    empty = ProjectConfig.from_mapping(
        {"project": {"name": "x"}, "model": {"backbone": "ultrabert-150m"}}
    )
    with pytest.raises(ConfigError, match="checkpoint is empty"):
        empty.require_honest_checkpoint()


def test_real_checkpoint_path_is_accepted_by_the_guard():
    config = ProjectConfig.from_mapping(
        {
            "project": {"name": "x"},
            "model": {"backbone": "ultrabert-150m", "checkpoint": "./weights/ultrabert-150m"},
        }
    )
    config.require_honest_checkpoint()
    assert "PINNED_CHECKPOINTS" in " ".join(config.warnings())


def test_find_and_load_walk_up_from_a_subdirectory(tmp_path, monkeypatch):
    project = tmp_path / "claims"
    (project / "data" / "raw").mkdir(parents=True)
    save_config(ProjectConfig.from_mapping(parse_yaml(CONFIG_TEMPLATE("claims"))),
                str(project / CONFIG_FILENAME))
    monkeypatch.chdir(project / "data" / "raw")
    assert find_config() == str(project / CONFIG_FILENAME)
    assert load_config().project.name == "claims"


def test_missing_config_explains_the_next_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert find_config() is None
    with pytest.raises(ConfigError, match="jevkit init"):
        load_config()


def test_broken_config_names_the_file(tmp_path):
    path = tmp_path / CONFIG_FILENAME
    path.write_text("project:\n  name: x\ndecision:\n  enforce_schema: false\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(path))
    assert str(path) in str(excinfo.value)


def test_profiles_cover_the_published_ranges():
    assert PROFILES["quickstart"].covers(50)
    assert PROFILES["quickstart"].covers(500)
    assert not PROFILES["quickstart"].covers(501)
    assert PROFILES["standard"].covers(5000)
    assert PROFILES["advanced"].covers(50_000)
    assert PROFILES["advanced"].covers(12_000)


def test_profile_mismatch_is_reported_with_a_suggestion():
    profile, notes = resolve_profile("quickstart", 40)
    assert profile.name == "quickstart"
    assert "do not fit" in notes[0]
    assert ">= 50" in notes[0] or "50" in notes[0]

    _, notes = resolve_profile("quickstart", 4000)
    assert "standard" in notes[0]

    _, notes = resolve_profile("quickstart", 200)
    assert notes == ()


def test_unknown_profile_lists_the_choices():
    with pytest.raises(KeyError, match="quickstart"):
        resolve_profile("turbo", 10)


def test_train_config_translates_the_profile_budget():
    profile, _ = resolve_profile("quickstart", 200)
    config = train_config(profile, seed=7, checkpoint_dir="/tmp/ckpt")
    assert config.epochs == profile.epochs
    assert config.learning_rate == profile.learning_rate
    assert config.seed == 7
    assert config.max_seconds == profile.max_minutes * 60
    assert config.checkpoint_dir == "/tmp/ckpt"
    # an explicit wall clock from the command line wins over the profile budget
    assert train_config(profile, max_seconds=5.0).max_seconds == 5.0
