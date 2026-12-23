"""Tests for the SVG viewport safety net (``fit_svg_viewbox_to_content``).

The headless renderer sizes the canvas to node/edge geometry but omits
association-end labels, so a self-referential association's left-anchored labels
get clipped. The post-processor must expand the root viewport to include them,
while leaving already-fitting diagrams untouched.
"""

import re
from xml.dom import minidom

import pytest

from besser.utilities.web_modeling_editor.backend.services.svg_postprocess import (
    fit_svg_viewbox_to_content,
)

# A node at x=25..185, plus a self-loop group at x=15 whose "manager" label is
# right-anchored and therefore extends to the left, past x=0.
_SELF_LOOP_SVG = (
    '<svg width="201" height="101" xmlns="http://www.w3.org/2000/svg">'
    '<svg x="25" y="15" width="160" height="70" class="Employee"><g></g></svg>'
    '<svg x="15" y="38" width="10" height="23" class="manages"><g>'
    '<text x="2" y="0" dy="-10" text-anchor="end">manager</text>'
    '</g></svg>'
    '</svg>'
)

_FITTING_SVG = (
    '<svg width="200" height="100" xmlns="http://www.w3.org/2000/svg">'
    '<svg x="20" y="15" width="160" height="70" class="A"><g></g></svg>'
    '</svg>'
)


def _viewbox(svg):
    match = re.search(r'viewBox="([^"]+)"', svg)
    return [float(v) for v in match.group(1).split()] if match else None


def test_left_overflowing_label_expands_viewbox():
    out = fit_svg_viewbox_to_content(_SELF_LOOP_SVG)
    vb = _viewbox(out)
    assert vb is not None
    min_x, _min_y, width, _height = vb
    # The clipped "manager" label starts well left of 0; the viewBox must too.
    assert min_x < 0
    # And the canvas must widen to cover it.
    assert width > 201


def test_content_within_bounds_is_unchanged():
    assert fit_svg_viewbox_to_content(_FITTING_SVG) == _FITTING_SVG


def test_malformed_input_returned_unchanged():
    assert fit_svg_viewbox_to_content("not an svg") == "not an svg"
    broken = '<svg width="10" height="10"><rect></svg>'  # unbalanced tags
    # Must never raise, even on unparseable markup.
    assert isinstance(fit_svg_viewbox_to_content(broken), str)


def test_xml_declaration_and_own_viewbox_are_kept():
    """The React Flow renderer writes an XML declaration and a viewBox whose origin is not 0,0."""
    svg = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-300 -500 200 600" width="200" height="600">'
           '<text x="-290" y="{y}">Library</text></svg>')
    fitting = svg.format(y=-400)
    assert fit_svg_viewbox_to_content(fitting) == fitting
    overflowing = fit_svg_viewbox_to_content(svg.format(y=300))
    assert overflowing.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<svg ')
    assert _viewbox(overflowing) == [-308.0, -508.0, 216.0, 832.0]
_OVERFLOWING_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50" width="50" height="50">'
    '<text x="10" y="10">a long label that overflows</text></svg>'
)


def test_rewrites_only_the_root_tag():
    assert fit_svg_viewbox_to_content(_OVERFLOWING_SVG) == (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8.0 -14.0 269.0 72.0" width="269.0" height="72.0">'
        '<text x="10" y="10">a long label that overflows</text></svg>'
    )


@pytest.mark.parametrize("svg", [_OVERFLOWING_SVG, _SELF_LOOP_SVG], ids=["viewbox", "no-viewbox"])
@pytest.mark.parametrize(
    "prolog",
    [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<!-- é: not the root: <svg width="1"> -->\n',
        '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">\n',
        '<!DOCTYPE svg [<!ENTITY label "a ]> b">]>\n',
        '<?xml version="1.0"?>\n<!-- diagram -->\n<!DOCTYPE svg>\n',
    ],
    ids=["declaration", "comment", "doctype", "doctype-subset", "all"],
)
def test_prolog_is_kept_and_the_root_is_resized(prolog, svg):
    """The viewBox was written into ``<?xml ...?>``, which no viewer could open."""
    out = fit_svg_viewbox_to_content(prolog + svg)
    assert out == prolog + fit_svg_viewbox_to_content(svg)
    root = minidom.parseString(out).documentElement
    assert root.tagName == "svg"
    assert root.getAttribute("viewBox").split()[2:] == [root.getAttribute("width"), root.getAttribute("height")]


def test_greater_than_sign_in_a_root_attribute():
    svg = _OVERFLOWING_SVG.replace("<svg ", '<svg aria-label="A -> B" ', 1)
    root = minidom.parseString(fit_svg_viewbox_to_content(svg)).documentElement
    assert root.getAttribute("aria-label") == "A -> B"
    assert root.getAttribute("width") == "269.0"
