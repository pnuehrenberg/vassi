.. meta::
   :description: The installation of vassi with uv, conda or plain Python, a check, notebooks, optional packages, and the supported computers.

Installation
============

One command installs vassi in an environment, a folder with Python 3.12 or later and its
packages: ``uv add vassi`` or ``pip install vassi``. If you do not have an environment yet,
create one with uv, conda or plain Python. The commands below also install scikit-learn, for the
classifiers in the guides. Paste them into a terminal, for example "PowerShell" on Windows or
"Terminal" on macOS and Linux, and press Enter.

**If your computer has Windows and an ARM processor**, such as Snapdragon, use the commands under
:ref:`windows-on-arm`.

.. _installation-with-uv:

uv (recommended)
----------------

`Install uv <https://docs.astral.sh/uv/getting-started/installation/#standalone-installer>`_,
and open a new terminal. The commands below create a folder for your project and install vassi in
it. Replace ``my-project`` in both lines with the name that you want for this folder. You can use
any name without spaces, except ``vassi``.

.. code-block:: bash

   uv init --bare --pin-python --python 3.14 my-project
   cd my-project
   uv add vassi scikit-learn

In a project that you already have, run only the last line. Save your scripts in the folder of
the project, and run the line with ``cd`` again in every new terminal. Write ``uv run`` before
``python``, ``jupyter`` and ``vassi``, for example ``uv run python my_script.py``, and ``uv add``
in place of ``pip install``.

.. _installation-with-conda:

conda
-----

`Install Miniforge <https://conda-forge.org/download/>`_, or use Anaconda or Miniconda if you
have it. On Windows, open "Miniforge Prompt" or "Anaconda Prompt". Then run:

.. code-block:: bash

   conda create -y -n vassi --override-channels -c conda-forge python=3.14
   conda activate vassi
   pip install vassi scikit-learn

The first line replaces an environment with the name ``vassi``, if you have one. Run the second
line again in every new terminal.

.. _installation-with-python:

Plain Python
------------

Use Python 3.12 or later, for example from `python.org <https://www.python.org/downloads/>`_. On
macOS and Linux, run:

.. code-block:: bash

   python3 -m venv vassi-env
   source vassi-env/bin/activate
   pip install vassi scikit-learn

On Windows, open "Command Prompt" and run:

.. code-block:: bat

   py -m venv vassi-env
   vassi-env\Scripts\activate
   pip install vassi scikit-learn

Run the second line again in every new terminal.

.. _windows-on-arm:

Windows with an ARM processor
-----------------------------

vassi needs the Python for Intel processors, which also runs on these computers. To see the
processor of your computer, open "System" and then "About" in the settings of Windows. First
install uv, Miniforge or Python with the links above.

With uv, replace ``my-project`` with the name of your folder, and run:

.. code-block:: bash

   uv init --bare --python 3.14 my-project
   cd my-project
   uv python pin cpython-3.14-windows-x86_64
   uv add vassi scikit-learn

With conda, run:

.. code-block:: bash

   conda create -y -n vassi --platform win-64 --override-channels -c conda-forge python=3.14
   conda activate vassi
   pip install vassi scikit-learn

With plain Python, you need the "Python install manager" from python.org. Open "Command Prompt"
and run:

.. code-block:: bat

   py install 3.14-64
   py -V:3.14-64 -m venv vassi-env
   vassi-env\Scripts\activate
   pip install vassi scikit-learn

With conda or plain Python, run the line with ``activate`` again in every new terminal.

.. _check:

Check
-----

With uv, run this command in the folder of your project. With conda or plain Python, leave out
``uv run``.

.. code-block:: bash

   uv run python -c "import vassi; print('vassi works')"

It prints ``vassi works``. If this or another command fails, see :ref:`problems`. Next, run the
script of :doc:`getting_started`.

.. _notebooks:

Notebooks
---------

Run ``uv add jupyterlab`` or ``pip install jupyterlab`` once. Start JupyterLab with
``uv run jupyter lab`` or ``jupyter lab``. JupyterLab in the environment ``(base)`` of conda does
not find vassi.

Optional packages
-----------------

``pip install "vassi[all]"`` installs the packages of both groups. You can also choose one:

- ``pip install "vassi[classifiers]"`` installs XGBoost, and scikit-learn, which vassi needs for
  all classifiers. On Linux, XGBoost needs about 300 MB.
- ``pip install "vassi[review]"`` installs the packages of
  :doc:`vassi.review <guides/reviewing_observations>`, which shows intervals in a table and
  plays their videos. On a Mac, they need macOS 14 or later.

.. _supported-computers:

Supported computers
-------------------

- **Windows** 10 or 11, 64 bit, with a processor from Intel or AMD, or Windows 11 with an ARM
  processor.
- **macOS** 12 or later, with a processor from Apple (M1 or later). "About This Mac" in the Apple
  menu shows both.
- **Linux** with a processor from Intel or AMD: Ubuntu 20.04, Debian 10, Rocky Linux 8, or
  later. Other systems need version 2.28 or later of glibc, the C library of the system. The
  first line of ``ldd --version`` shows it.

vassi was tested on Windows Server 2022 and 2025, Windows 11 (ARM), macOS 15, Rocky Linux 8
and Ubuntu 22.04 to 26.04, with Python 3.12 to 3.14.

.. _install-from-source-on-a-cluster:
.. _problems-of-the-build:
.. _build-of-the-review-interface:

Build from source
-----------------

- :doc:`build_from_source` is for other computers, such as a Mac with an Intel processor or
  Linux on an ARM processor. If the build fails, read :ref:`build-problems`.
- :doc:`clusters` describes the installation on a cluster. With an older Linux or an ARM
  processor, a cluster needs a :ref:`build with its modules <build-with-modules>`.
- :ref:`interface-build` is for an installation of ``vassi.review`` from the repository.
