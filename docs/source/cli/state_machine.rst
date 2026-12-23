:orphan:

Changing a state machine from the command line
==============================================

``besser model`` changes a state machine in its ``.py`` file, one command per
change, as it does :ref:`classes, screens and agents <cli-model>`: only the
characters of the change are written, and the file is written only when the
result loads, holds the change and is as valid as before.

.. code-block:: console

   $ besser new model.py --kind state_machine
   $ besser model add-state returned --code "def restock(session): session.set('restocked', True)"
   warning: no transition leads to state 'returned': besser model add-transition FROM returned --event EVENT
   model.py: added state 'returned' running restock()
   $ besser model add-transition shipped returned --event parcel_refused
   model.py: added transition shipped -> returned on event parcel_refused (a new event)
   $ besser model add-transition returned cancelled --condition refund_allowed
   model.py: added transition returned -> cancelled when refund_allowed()
   $ besser model set-body shipped --fallback --code "def report_loss(session): session.set('lost', True)"
   model.py: state 'shipped', when something fails, runs report_loss()
   $ besser model rename parcel_refused delivery_failed
   model.py: renamed event 'parcel_refused' to 'delivery_failed'

``besser info`` prints the machine in the same words (with ``--json``, the
model's ``state_machine`` key):

.. code-block:: console

   $ besser info model.py
   model.py: 1 model
     order_lifecycle (StateMachine 'OrderLifecycle'): 6 states
       state created (initial)
         -> paid on event payment_received
         -> cancelled on event order_cancelled
       state paid: code paid_body()
         -> shipped on event parcel_sent
         -> cancelled on event order_cancelled when refund_allowed()
       state shipped: else code report_loss()
         -> delivered on event parcel_received
         -> returned on event delivery_failed
       state delivered (final)
       state cancelled (final): code cancelled_body()
       state returned: code restock()
         -> cancelled when refund_allowed()

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Operation
     - What it does
   * - ``add-state-machine NAME``
     - Adds a state machine to a file that has none, and to the file's
       ``Project``. The first state added is the initial one.
   * - ``add-state NAME [--final] [--code CODE]``
     - Adds a state; ``--code`` is the function it runs, ``def name(session): ...``.
   * - ``set-initial STATE``
     - Makes a state the initial one.
   * - ``add-transition FROM TO [--event EVENT] [--condition CODE]``
     - On an event, on a condition, on an event if the condition holds, or, with
       neither, at once. An event the file does not have is created. A condition is
       a function, ``def name(session, params): ...``, or the name of a condition
       of the file.
   * - ``remove-transition FROM TO [--event EVENT] [--condition NAME]``
     - With its event or condition when several lead there. The event, condition
       and function that nothing else uses go with it.
   * - ``set-body STATE --code CODE [--fallback]``
     - Sets the function a state runs (``--fallback``: when something fails), in
       place of the one it has.
   * - ``remove-body STATE [--fallback]``
     - Removes it.
   * - ``rename PATH NEW_NAME``, ``remove PATH``
     - A state or an event (``state.x`` or ``event.x`` when both have the name), or,
       for ``rename``, the machine. A removed state or event takes its transitions
       along.

A conversational agent has the operations ``add-state``, ``set-initial``,
``add-transition``, ``remove-transition``, ``rename`` and ``remove`` too. An
option that only the other kind of model has is refused:

.. code-block:: console

   $ besser model add-state x --reply Hello
   error: add-state x Hello: --reply is for the agent of a file, not for its state machine (model.py not changed)

In a file with both, ``--use NAME`` says which one to change when the command
does not.

States, transitions and bodies that the file makes in a loop or a helper function
are not edited: the error names the line. The editor's diagram has no automatic
transition and one condition per transition: ``besser convert`` to ``.json`` warns
about what it leaves out.
