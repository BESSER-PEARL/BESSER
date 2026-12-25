"""A routed stack named "Rocket" or "Cargo" is Rust.

Bare "rocket" and "cargo" left the Rust keywords because they are usually the
domain ("a cargo tracking company"). The routing answer's ``unsupported_stack``
is a stack name the router chose, so there the bare name counts, and only the
bare name: in a longer routed name the words are the domain again ("Python
rocket simulator" is not Rust).
"""

import pytest

from besser.spec_driven_agent.planning.stack_metadata import detect_idiom_stack


@pytest.mark.parametrize("stack", ["Rocket", "Cargo", " rocket  Framework "])
def test_a_routed_rust_framework_name_gets_the_rust_idioms(stack):
    assert detect_idiom_stack(stack) == "rust_axum"


@pytest.mark.parametrize("stack, idiom", [
    ("Cargo tracking (FastAPI)", "python_web"),
    ("Python rocket simulator", None),
    ("Go (cargo tracking API)", None),
    ("NestJS (model rocket club)", "generic"),
    ("Unity rocket game", None),
    ("Rocket.Chat app", None),
    ("Node.js cargo API", None),
    ("Build a REST API for a cargo tracking company.", None),
])
def test_a_longer_routed_name_reads_the_words_as_the_domain(stack, idiom):
    assert detect_idiom_stack(stack) == idiom
