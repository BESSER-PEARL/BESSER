Put a project on GitHub: ``besser push``
========================================

``besser push OWNER/REPO [DIR]`` commits the files of a folder to a GitHub repository, with the
model as the web editor keeps it. The editor opens the repository with **Continue from GitHub**
(see :doc:`../web_editor_github` for the layout). The command needs one extra:

.. code-block:: bash

    pip install "besser[github]"

The token is read from ``GITHUB_TOKEN``, then ``GH_TOKEN``, then asked of GitHub's command line
(``gh auth token``). It is not an option, and it is not printed. It must be able to write to the
repository: *Contents* on a fine-grained token (*Pull requests* for ``--pull-request``,
*Administration* for ``--create``), or the ``repo`` scope on a classic one.

.. code-block:: console

    $ besser push ana/shop --create --render
    Sending 66 files to ana/shop (new, private), its default branch
    Pushed to https://github.com/ana/shop, branch main: 66 files added or changed
    To deploy it on Render, open https://render.com/deploy?repo=https://github.com/ana/shop
    Left out:
      .env: an environment file

    $ besser push ana/shop --message "Add my routes"
    Sending 64 files to ana/shop, branch main
    Pushed to https://github.com/ana/shop, branch main: 1 file added or changed

``DIR`` is the working directory when it holds a ``besser.toml``. ``--dry-run`` prints every file that
would be sent or deleted; it needs no token and makes no request. A new repository also gets a ``README.md``,
unless the folder has a README, in that format or another (``README.rst``).

The model
---------

The model is the one ``besser.toml`` names, for the project folder or for an output folder of it.
For a folder generated without one, name it:

.. code-block:: bash

    besser push ana/shop out/api --model library.py --create

It is written to ``buml/`` in the repository, not in your folder. A ``.py`` model is executed to load it.
Elements the repository's model already has keep their ids, and diagrams the places they were given in the
editor, so a diagram arranged or a page edited there meanwhile is merged with your change. The places in the repository also win over those a ``.py`` model states
(``layout``, in a BPMN, component or deployment diagram): move such a diagram in the editor.
A push without a model sends the code and warns that the editor cannot open the repository.

What is never sent
------------------

- what ``.gitignore`` excludes, in the folder or in the git repository around it. A repository that
  excludes the whole folder, as is common for generated code, is not asked about its files;
- ``.env`` files (``.env.example`` is sent), virtual environments, ``node_modules``, build output, ``*.zip``
  archives, databases, logs, caches, ``.git``, ``.idea``, ``.DS_Store``, links, and files over 100 MB;
- files and folders that tools keep credentials in: ``.netrc``, ``_netrc``, ``.npmrc``, ``.pypirc``, ``.pgpass``,
  ``.my.cnf``, ``.mylogin.cnf``, ``.htpasswd``, ``.git-credentials``, ``.aws``, ``.kube``, ``kubeconfig``,
  ``secrets.toml``, ``*.tfvars``, ``*.tfvars.json``, ``*.tfstate``, ``*.tfstate.*``, ``.dockercfg``,
  ``.docker/config.json``;
- key stores: ``*.p12``, ``*.pfx``, ``*.jks``, ``*.keystore``, ``*.kdbx``, ``*.ppk``;
- the ``MODEL.editor.json`` that ``besser open`` writes beside a model, and BESSER's own records (``.besser_*``)
  except ``.besser_generated.json``.

A secret in a file that would be sent stops the push. The message names the file and the key, not the
value:

.. code-block:: console

    $ besser push ana/bot bot --model bot.py
    error: nothing was sent: a secret would be, and a repository keeps it in its history (config.yaml: nlp.openai.api_key). Read it from an environment variable, or exclude the file in .gitignore. If it is no secret, --send-anyway FILE sends the file

What counts as a secret:

- a token or a private key with a known form, in every text file, and the password in the address of a database
  (``postgresql://user:password@host/shop``). Not when only your own computer or network knows the host, such as
  ``localhost``, a private address, or a name of one word such as ``db`` in a Compose file: the address is sent;
- in a configuration file (``.yaml``, ``.json``, ``.toml``, ``.ini``, ``.cfg``, ``.conf``, ``.properties``,
  ``.tf``) and in the settings of an agent in the model, any value under a key such as ``api_key``, ``token``,
  ``secret_key`` or ``password``. A placeholder is not one, nor is a reference (``${DB_PASSWORD}``) or the
  ``postgres``, ``admin`` or ``password`` of a database on your own computer. Translation files, in a folder
  such as ``locales``, are not looked at for keys.

In source code, a password written as a text (``SECRET_KEY = "..."``, as Django generates it) is only a
warning, and the file is sent: ``--dry-run`` shows it before anything is. So is one in a ``Dockerfile``
(``ENV``, ``ARG``), a shell, batch or PowerShell script, an XML file (Maven's ``settings.xml``, ``web.config``)
or the code of a notebook.

``--send-anyway FILE`` sends one file whatever it holds, such as an ``.npmrc`` without a token. ``FILE`` is its
path in the folder, as the message gives it.

The next pushes
---------------

History is never rewritten. After a push, ``.besser_github_source.json`` in the folder records the
commit it matches. With it:

- commits made on the branch since are merged, the model as a model and the code as git does. Your
  folder does not get them. When both sides changed the same lines the branch stays as it is, your push
  is kept on a ``besser/sync-...`` branch and the exit status is 1;
- a file you deleted from the folder is deleted from the repository.

Without that record, as in a new copy of the folder, files are only added: a push that would replace a
different file is refused. The record is of the last push alone: after ``--branch next``, a push to the
default branch has none until ``next`` is merged. ``--pull-request`` proposes the change instead: it pushes
to a new branch (``--branch`` names it) and opens a pull request to the default branch.

A repository holds the application of one folder. When another folder of the project was pushed to it
(the project first, then its ``app`` output, or the output first), the push is refused, as it would add
the application a second time beside the first; ``--dry-run`` warns of it. Push the first folder again, or
move its ``.besser_github_source.json`` into the new one: the next push then puts the new folder in the
place of the first.

A file that has the name of a folder of the repository, or the reverse, is refused, with
``--pull-request`` too, unless your last push sent what is there: the push would delete it.

.. code-block:: console

    $ besser push ana/shop --pull-request
    Sending 64 files to ana/shop, branch besser/update-8098345f
    Opened https://github.com/ana/shop/pull/1 (1 file added or changed)

``--create`` makes the repository in the account of the token, private unless ``--public``. For an
organization, create it on GitHub first.

Deploy on Render
----------------

``--render`` adds the ``render.yaml`` the editor writes and prints the link that deploys the repository;
nothing is deployed until you open it. It supports the output of the ``backend`` generator, of
``web_app`` without agents, and of ``agent`` when its folder is the one pushed. An app that asks people to sign in is
refused, because Render's free plan deletes its database at each restart: generate it with ``--option accounts=false``,
and without a :ref:`login component <gui-login>`, if everybody who has the address may use it. A ``render.yaml`` that
BESSER did not write is not replaced. Use ``--render`` again after a change of the project's folders.
