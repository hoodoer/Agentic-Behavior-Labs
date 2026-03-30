from abl.cli import parse_args


def test_parse_run():
    args = parse_args(["run", "--experiment", "process_loss"])
    assert args.command == "run" and args.experiment == "process_loss" and args.pilot is False

def test_parse_run_pilot():
    args = parse_args(["run", "--experiment", "test", "--pilot"])
    assert args.pilot is True

def test_parse_run_filters():
    args = parse_args(["run", "--experiment", "test", "--condition", "team_3", "--task", "S1"])
    assert args.condition == "team_3" and args.task == "S1"

def test_parse_score():
    args = parse_args(["score", "--experiment", "process_loss"])
    assert args.command == "score" and args.experiment == "process_loss"

def test_parse_analyze():
    args = parse_args(["analyze", "--experiment", "process_loss"])
    assert args.command == "analyze"
