.. meta::
   :description: Solutions to common problems with the installation of vassi, and the commands for updates and for the removal.

Problems and updates
====================

.. _problems:

Problems
--------

If the error is not on this page, open an
`issue <https://github.com/pnuehrenberg/vassi/issues>`_ with all of the text in the terminal.

``uv: command not found``, ``command not found: uv`` or ``The term 'uv' is not recognized``
   Close the terminal and open a new one. If the error remains,
   `install uv <https://docs.astral.sh/uv/getting-started/installation/#standalone-installer>`_
   again.
``conda: command not found``, ``command not found: conda`` or ``'conda' is not recognized``
   On Windows, use "Miniforge Prompt" or "Anaconda Prompt" from the Start menu. On macOS and
   Linux, run ``~/miniforge3/bin/conda init bash zsh``, and open a new terminal.
``can't open file`` after ``py install``
   Your computer has an older version of the command ``py``. Uninstall "Python launcher" in the
   settings of Windows, and install the
   `Python install manager <https://www.python.org/downloads/windows/>`_.
``No module named 'vassi'``, ``No `pyproject.toml` found``, ``externally-managed-environment``, or the terminal does not find ``python`` or ``pip``
   The environment of vassi is not active. In a project with uv, go to its folder with ``cd``,
   and write ``uv run python`` in place of ``python``, and ``uv add`` in place of
   ``pip install``. With conda or plain Python, run the line with ``activate`` under
   :doc:`installation` again. If you do not have an environment yet, create one with these
   commands.
``ensurepip is not available``
   Ubuntu and Debian have a separate package for environments. Run
   ``sudo apt install python3-venv``, and repeat the commands.
``running scripts is disabled on this system``
   PowerShell does not activate the environment. Open "Command Prompt" from the Start menu, and
   repeat the command there.
``No module named 'sklearn'``
   Run ``uv add scikit-learn`` or ``pip install scikit-learn``.
``No solution found when resolving dependencies``
   Your project allows Python before 3.12. Write ``requires-python = ">=3.12"`` in its file
   ``pyproject.toml``, and run ``uv python pin 3.14``. Then repeat the command.
``No matching distribution found for vassi``
   Python is older than 3.12, or the computer is not connected to the internet. uv and conda
   install a later version with the commands under :doc:`installation`.
``Failed to build`` with the name vassi
   vassi lacks a compiled package for your computer or your Python. On Windows with an ARM
   processor, use the commands under :ref:`windows-on-arm`. If your computer is not under
   :ref:`supported-computers`, follow :doc:`build_from_source`. Otherwise, your Python is a
   32-bit or free-threaded version, or one for Intel processors on a Mac with an Apple
   processor. Install uv, run ``uv python install 3.14``, and create a new project with the
   commands under :ref:`installation-with-uv` and another name.
``XGBoost Library (xgboost.dll) could not be loaded`` or ``DLL load failed while importing skia``
   The C++ library of Microsoft is missing. Download
   `vc_redist.x64.exe <https://aka.ms/vc14/vc_redist.x64.exe>`_ and run it.

If your computer compiles vassi and the build fails, read :ref:`build-problems`.

.. _updates:

Updates
-------

``uv sync --upgrade-package vassi`` or ``pip install --upgrade vassi`` installs the newest
version.

To repeat an analysis later, keep the files ``pyproject.toml`` and ``uv.lock`` of your project.
``uv sync`` then installs the same versions of all packages again. In other environments, save
the output of ``pip freeze``.

Removal
-------

``uv remove vassi`` or ``pip uninstall vassi`` removes vassi. To remove the other packages too,
delete the folder ``.venv`` in the folder of your project, for example with ``rm -r .venv``.
Your scripts stay. With conda, run ``conda deactivate`` and ``conda env remove -n vassi``. With
plain Python, delete the folder ``vassi-env``.

You can also
`remove uv and its Python <https://docs.astral.sh/uv/getting-started/installation/#uninstallation>`_.
