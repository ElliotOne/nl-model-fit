"""Words for the two themes. The logic is identical; only the vocabulary changes.

Christmas mode is the default for the holidays. Plain mode is for screenshots in a design review,
or for the other eleven months.
"""

from __future__ import annotations

from typing import Literal

ThemeName = Literal["christmas", "plain"]

_WORDS: dict[str, dict[str, str]] = {
    "christmas": {
        "tagline": "Who's been nice? The cheapest model that is good enough for your task.",
        "nice": "Nice",
        "naughty": "Naughty",
        "checked_twice": "Checked twice",
        "error": "Snowed in",
        "nice_list": "Nice List",
        "naughty_list": "Naughty List",
        "on_list": "On the Nice List",
        "off_list": "On the Naughty List",
        "judge": "Elf judge",
        "recommended": "Top of the Nice List",
        "no_recommendation": "Nobody made the Nice List",
        "run": "Start the run",
        "reps": "Repetitions",
        "theme_switch": "Plain mode",
        "checked_twice_help": "Passed on some repetitions and failed on others",
        "error_help": "No usable answer: the provider failed after retries",
    },
    "plain": {
        "tagline": "The cheapest model that is good enough for your task.",
        "nice": "Pass",
        "naughty": "Fail",
        "checked_twice": "Unstable",
        "error": "Error",
        "nice_list": "list of models that passed",
        "naughty_list": "Failed the gate",
        "on_list": "Passed the gate",
        "off_list": "Failed the gate",
        "judge": "AI judge",
        "recommended": "Recommended",
        "no_recommendation": "No model passed the gate",
        "run": "Start the run",
        "reps": "Repetitions",
        "theme_switch": "Christmas mode",
        "checked_twice_help": "Passed on some repetitions and failed on others",
        "error_help": "No usable answer: the provider failed after retries",
    },
}


def words(theme: str) -> dict[str, str]:
    return _WORDS.get(theme, _WORDS["christmas"])


def verdict_word(theme: str, verdict: str) -> str:
    return words(theme).get(verdict, verdict)


def normalise_theme(value: str | None) -> ThemeName:
    return "plain" if value == "plain" else "christmas"
