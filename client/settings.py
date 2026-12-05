"""Small JSON CLI defaults shared by server and Jetson; no ML or hardware imports."""

import argparse
import json
from pathlib import Path
import sys


def parse_with_config(parser, argv=None, *, path_fields=(), env_defaults=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser.add_argument("--config", type=Path, help="JSON defaults; explicit CLI options override")
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path)
    path = probe.parse_known_args(argv)[0].config
    actions = {action.dest: action for action in parser._actions}
    initial = {name: action.default for name, action in actions.items()}
    defaults = {}
    if path is not None:
        try:
            path = path.expanduser().resolve()
            values = json.loads(path.read_text())
            if not isinstance(values, dict):
                raise ValueError("Config must be a JSON object")
            unknown = set(values) - (set(actions) - {"help", "config"})
            if unknown:
                raise ValueError("Unknown config fields: " + ", ".join(sorted(unknown)))
            for name, value in values.items():
                action = actions[name]
                if isinstance(
                    action,
                    (
                        argparse._StoreTrueAction,
                        argparse._StoreFalseAction,
                        argparse.BooleanOptionalAction,
                    ),
                ):
                    if type(value) is not bool:
                        raise ValueError(name + " must be boolean")
                elif value is not None:
                    multiple = action.nargs in ("+", "*") or isinstance(action.nargs, int)
                    items = value if multiple else [value]
                    if multiple and (
                        not isinstance(items, list)
                        or isinstance(action.nargs, int)
                        and len(items) != action.nargs
                    ):
                        raise ValueError(name + " has invalid item count")
                    converted = []
                    for item in items:
                        if action.type is int and type(item) is not int:
                            raise ValueError(name + " must be an integer")
                        if action.type is float and type(item) not in (int, float):
                            raise ValueError(name + " must be numeric")
                        if action.type is not None:
                            item = action.type(item)
                        if action.type is Path or name in path_fields:
                            resolved = Path(item).expanduser()
                            resolved = (
                                resolved.resolve()
                                if resolved.is_absolute()
                                else (path.parent / resolved).resolve()
                            )
                            item = resolved if action.type is Path else str(resolved)
                        if action.choices is not None and item not in action.choices:
                            raise ValueError("Invalid " + name)
                        converted.append(item)
                    value = converted if multiple else converted[0]
                defaults[name] = value
                if value is not None and action.required:
                    action.required = False
        except (OSError, ValueError, TypeError) as exc:
            parser.error("Invalid --config: " + str(exc))
    defaults.update({name: value for name, value in (env_defaults or {}).items() if value})
    explicit = {token.split("=", 1)[0] for token in argv if token.startswith("-")}
    for group in parser._mutually_exclusive_groups:
        selected = [a for a in group._group_actions if explicit.intersection(a.option_strings)]
        if selected:
            for action in group._group_actions:
                if action not in selected:
                    defaults[action.dest] = initial[action.dest]
        else:
            active = [
                a.dest
                for a in group._group_actions
                if defaults.get(a.dest, initial[a.dest]) not in (None, False)
            ]
            if len(active) > 1:
                parser.error("Mutually exclusive config fields: " + ", ".join(active))
    parser.set_defaults(**defaults)
    return parser.parse_args(argv)
