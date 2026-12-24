Design rules
============

Three rules for the apps BESSER generates and for the web editor. Check each one
that your change can affect before you open a pull request.

1. Text is readable in light and dark
-------------------------------------

Text has a contrast of at least 4.5:1 against what is seen behind it, in the light
and the dark setting. This also holds on see-through panels and while something is
pointed at.

**Check:** look at it in light and in dark. A generated app follows the device's
setting; the editor has its own switch. In both, point at rows, buttons and links.
Where text looks faint, pick its color and the color behind it from the screen, and
put both in a contrast checker.

**Example:** ``besser/generators/react/templates/src/components/runtime/surfaces.ts``.
On a dark device it adds up the see-through layers behind a text of the design before
it measures the contrast.

2. Everything works at a width of 390 px
----------------------------------------

Everything can be reached and tapped on a screen 390 px wide, and the page does not
scroll sideways. A wide part, such as a tab strip, may scroll inside its own box.

**Check:** set the browser's device view to a width of 390 px. Open every menu and
dialog and use each button in it. In the console,
``document.documentElement.scrollWidth`` is at most 390.

**Example:** ``besser/generators/react/templates/src/index.css.j2``. On a narrow screen
navigation bars wrap, and buttons and fields are at least 44 x 44 px, unless the
design sets this itself.

3. Saved projects keep their meaning
------------------------------------

A project saved by an older version means the same after an update. A new default
applies to new elements only: where an old file lacks the new key, read it as it was
read before the key existed.

**Check:** remove the new key from a saved project and open it on ``development`` and
on your branch. What the key controls is the same in both.

**Example:** ``_read_end_navigable`` in
``besser/utilities/web_modeling_editor/backend/services/converters/json_to_buml/class_diagram_processor.py``.
Without ``sourceNavigable``, the type of the relationship decides, as it did before the
key existed.
