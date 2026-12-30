.. meta::
   :description: The installation of vassi with conda, with apt or on a computing cluster, with a check, updates, removal, and the solution of common problems.

Installation
============

The command ``pip install vassi`` downloads the source code of vassi from PyPI, the
online collection of Python packages. Your computer then compiles it into runnable code.
This build needs other software, which you install first:
:ref:`with conda <installation-with-conda>` or :ref:`with apt <installation-with-apt>` on
your own computer, or
:ref:`with the modules of a computing cluster <install-from-source-on-a-cluster>`.

Requirements
------------

- **A computer with Linux** and a processor from Intel or AMD. The installation was tested
  on Ubuntu 24.04 and 26.04 and on Rocky Linux 8 and 9. macOS and Windows were not tested.
  On Windows, you can try Ubuntu in WSL, which was not tested either.
- **Python** 3.12 or later. vassi was tested with 3.12, 3.13 and 3.14.

.. _install-from-source:

Install from source
-------------------

The build takes 4 to 6 minutes on a desktop computer with an Intel i9-9900X, and up to
2.2 GB of memory. It needs this software:

- **Rust** 1.88 or later. A part of vassi is written in this language, and Rust compiles it.
- **A C compiler**, which Rust uses to put the compiled parts together.
- **LLVM 22**, a library that compiles code. vassi needs it for the installation, and
  later to compile the features that your scripts define. Do not remove LLVM after the
  installation.

There are two ways to get this software on your own computer. If you are not sure, use
conda. It does not need administrator rights, and it puts everything into one folder that
you can delete. For a computing cluster, read :ref:`install-from-source-on-a-cluster`.

Copy the commands into a terminal, one block after the other. The parts from "Installation
with uv" to "Build of the review interface" are for special cases.

.. _installation-with-conda:

Installation with conda
~~~~~~~~~~~~~~~~~~~~~~~

This way needs about 6 GB of free disk space.

1. Install miniforge, which contains the command ``conda``. Leave this step out if
   ``conda --version`` already prints a version.

   .. code-block:: bash

      curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
      bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
      ~/miniforge3/bin/conda init

   If the command ``curl`` is missing, write ``wget`` in place of ``curl -L -O``. Then
   close the terminal and open a new one. The line in which you type now starts with
   ``(base)``.

2. Create an environment with the name ``vassi``. An environment is a folder with
   software that does not affect the rest of your computer.

   .. code-block:: bash

      conda create -n vassi --override-channels -c conda-forge python=3.12 rust "llvmdev=22.*" c-compiler binutils

   conda lists the packages and asks ``Proceed ([y]/n)?``. Press Enter. All packages come
   from conda-forge, even if your conda is set up for other sources.

3. Activate the environment. The line now starts with ``(vassi)``. Do this again in every
   new terminal in which you use vassi.

   .. code-block:: bash

      conda activate vassi

4. Install vassi, and scikit-learn for the classifiers.

   .. code-block:: bash

      pip install vassi
      pip install scikit-learn

   ``pip`` prints ``Building wheel for vassi (pyproject.toml): still running...`` while
   it compiles. The first command is done when it prints ``Successfully installed``.

Continue with the :ref:`check <check>`.

.. _installation-with-apt:

Installation with apt
~~~~~~~~~~~~~~~~~~~~~

This way is for Ubuntu and needs administrator rights, and about 4 GB of free disk space.

1. Install the software.

   On Ubuntu 26.04, everything comes from the package server of Ubuntu:

   .. code-block:: bash

      sudo apt update
      sudo apt install build-essential python3-venv cargo llvm-22-dev

   On Ubuntu 24.04, LLVM 22 comes from the package server of the LLVM project, and Rust
   from its installer ``rustup``:

   .. code-block:: bash

      sudo apt update
      sudo apt install build-essential python3-venv rustup wget
      rustup default stable
      wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/trusted.gpg.d/apt.llvm.org.asc > /dev/null
      echo "deb http://apt.llvm.org/noble/ llvm-toolchain-noble-22 main" | sudo tee /etc/apt/sources.list.d/llvm-22.list
      sudo apt update
      sudo apt install llvm-22-dev

2. Create a virtual environment, a folder for Python packages, and activate it. Do the
   second line again in every new terminal in which you use vassi.

   .. code-block:: bash

      python3 -m venv ~/vassi-env
      source ~/vassi-env/bin/activate

3. Install vassi, and scikit-learn for the classifiers.

   .. code-block:: bash

      pip install vassi
      pip install scikit-learn

Continue with the :ref:`check <check>`.

.. _install-from-source-on-a-cluster:

Installation with the modules of a cluster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most clusters provide software as modules, which you activate with ``module load``. Use the
modules that fit, and install the rest with conda. If no module fits, follow all steps
under :ref:`installation-with-conda`. Work on the login node, and read :doc:`clusters` for
the space in your home folder and for the jobs.

1. Look for these modules. The names differ between clusters.

   ==========  =======================  ============================================
   Software    List of the modules      Check after ``module load``
   ==========  =======================  ============================================
   Rust        ``module avail rust``    ``rustc --version``: 1.88 or later
   C compiler  ``module avail gcc``     ``cc --version``: tested with 13, 14 and 15
   LLVM 22     ``module avail llvm``    ``llvm-config --version``: starts with 22
   Python      ``module avail python``  ``python3 --version``: 3.12 or later
   ==========  =======================  ============================================

   LLVM modules of manufacturers such as AMD, Cray or Intel often lack ``llvm-config`` or
   the library ``libLLVM``. The module is complete if both commands work:

   .. code-block:: bash

      llvm-config --version
      ls $(llvm-config --libdir)/libLLVM*.so*

2. Load the modules that fit, for example:

   .. code-block:: bash

      module load rust/1.89
      module load gcc/14

3. Create a conda environment with the software that is missing. If you do not have conda,
   install it with step 1 under :ref:`installation-with-conda`. These commands are for
   Rust and the C compiler from modules, and Python and LLVM from conda. If LLVM comes from
   conda, take Python from conda too, even if there is a module for it:

   .. code-block:: bash

      conda create -n vassi --override-channels -c conda-forge python=3.12 "llvmdev=22.*"
      conda activate vassi

   In other cases, change the list of packages:

   - Without a module for Rust, add ``rust``.
   - Without a module for the C compiler, add ``c-compiler binutils``.
   - With LLVM from a module, leave out ``"llvmdev=22.*"``, and set the variables in
     :ref:`llvm-in-another-folder`. ``llvm-config --prefix`` prints the folder.
   - With LLVM and Python from modules, you do not need conda. Create and activate a
     virtual environment as in step 2 under :ref:`installation-with-apt`, and set the
     variables for LLVM as well.

4. Install vassi, and scikit-learn for the classifiers. The first command prints the path
   of the Rust that compiles vassi. The build uses all processors that it finds. To use
   only four, first run ``export CARGO_BUILD_JOBS=4``. If your cluster does not allow long
   commands on the login node, run the build in a job on a node with access to the
   internet.

   .. code-block:: bash

      command -v rustc
      pip install vassi
      pip install scikit-learn

5. Run the :ref:`check <check>`, and write the modules into the file :ref:`env.sh <env-sh>`.

Installation with uv
~~~~~~~~~~~~~~~~~~~~

If you use uv for your project, get the software in one of the ways above. If you chose
conda, activate its environment, and create the environment of the project with the Python
from conda. The LLVM from conda does not work with every other Python:

.. code-block:: bash

   uv venv --python "$CONDA_PREFIX/bin/python"

Then add vassi in the folder of the project:

.. code-block:: bash

   uv add vassi
   uv add scikit-learn

Continue with the :ref:`check <check>`. Put ``uv run`` before the commands in this
documentation, for example ``uv run python check.py``, and write ``uv add`` in place of
``pip install``.

.. _llvm-in-another-folder:

LLVM in another folder
~~~~~~~~~~~~~~~~~~~~~~

If you already have LLVM 22 in another folder, for example from a module of a cluster, set
two variables before you install vassi. Replace ``/path/to/llvm`` by the folder that
contains ``bin/llvm-config``.

.. code-block:: bash

   export LLVM_SYS_221_PREFIX=/path/to/llvm
   export RUSTFLAGS="-C link-arg=-Wl,-rpath,$($LLVM_SYS_221_PREFIX/bin/llvm-config --libdir)"

Then install vassi. With the first variable, the build finds LLVM. The second one writes the
folder into the compiled part of vassi, which then finds ``libLLVM`` when you use it.

``pip`` keeps the compiled package. If you installed vassi before you set the variables, or if
the folder has changed, tell ``pip`` to compile it again:

.. code-block:: bash

   pip uninstall -y vassi
   pip install --no-cache-dir vassi

.. _installation-from-the-repository:

Installation from the repository
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The repository on GitHub can contain changes that are not in the newest version yet. To
install its present state, get the software in one of the ways above, and activate the
environment. ``pip`` also needs git, which ``conda install -c conda-forge git`` or
``sudo apt install git`` installs. Then run:

.. code-block:: bash

   pip uninstall -y vassi
   pip install git+https://github.com/pnuehrenberg/vassi.git

The line for vassi in the output of ``pip freeze`` then ends with ``@`` and the id of the
commit, a state of the repository. To install this state again, use the same two commands,
and add ``@`` and the id to the end of the second one.

Installation from a clone
~~~~~~~~~~~~~~~~~~~~~~~~~

This section is for people who want to change vassi. Get the software in one of the ways
above, and activate the environment. You also need git, and the tests need ``ffmpeg`` and,
with apt, ``python3-dev``. Install them with ``conda install -c conda-forge git ffmpeg`` or
``sudo apt install git python3-dev ffmpeg``. Then run:

.. code-block:: bash

   git clone https://github.com/pnuehrenberg/vassi.git
   cd vassi
   pip install uv rust-just
   uv venv --python "$(command -v python)"
   uv sync

``uv sync`` creates a second environment in the folder ``.venv``, builds vassi in it, and
installs the packages for the development. In the clone, put ``uv run`` before a command
to run it in this environment. If you have changed Rust code, ``uv run`` first builds
vassi again. With the packages and the compiled files, a clone needs about 9 GB, and about
28 GB after ``just ci``.

If you chose apt, uv warns that ``VIRTUAL_ENV`` does not match the environment of the
project. You can ignore this warning.

- ``just ci`` generates the files that depend on the stubs (``.pyi``), formats and checks
  the code, and runs all tests. Run it before you commit.
- ``just docs`` builds these pages. Open ``docs/_build/index.html`` in a browser.

These two commands build vassi without optimization, which takes less time. The next
``uv sync`` or ``uv run`` builds it with optimization again.

The Rust code is in ``crates/``, the Python package with its stubs and tests in
``python/``, this documentation in ``docs/``, and the generator for signatures and
docstrings in ``tooling/``.

.. _build-of-the-review-interface:

Build of the review interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you installed vassi with ``pip install vassi``, you do not need this step. The repository
contains the interface of ``vassi.review`` in parts, and Node puts them together. All other
modules of vassi work without it. Get the software and git as described under
:ref:`installation-from-the-repository`, and run:

.. code-block:: bash

   git clone https://github.com/pnuehrenberg/vassi.git
   cd vassi
   pip install nodejs-wheel
   npm --prefix frontend ci
   npm --prefix frontend run build
   pip install ".[review]"

The last command compiles vassi again and replaces an installed one. The package
``nodejs-wheel`` contains Node with its command ``npm``. After the installation, you can
delete the folder ``vassi``. Delete it before you repeat these commands for an update.
``pip uninstall nodejs-wheel nodejs-wheel-binaries`` removes Node.

.. _check:

Check
-----

After the installation, activate the environment. Save these lines in a file ``check.py``,
or type them into an interactive Python, for example a notebook in JupyterLab:

.. code-block:: python

   from vassi.postural_features.common import speed
   from vassi.postural_features.expressions.temporal import Point

   kernel = speed(Point("rat", 1), windows=[3], fill="edge", cross=False).compile()
   print(kernel)

Run the file with ``python check.py``. If vassi and LLVM work, the output is:

.. code-block:: text

   Kernel(num_features=1, dimensionality=1, required_sources=["rat"], required_static_sources=[])

JupyterLab has to run in the same environment as vassi. In the active environment,
``pip install jupyterlab`` installs it, and ``jupyter lab`` starts it.

Next, run the script of :doc:`getting_started`. It also uses scikit-learn.

Classifiers
-----------

vassi trains classifiers of scikit-learn, and others with the same interface, such as
XGBoost. It needs scikit-learn for all of them. The commands for the installation include
it. If you want to use XGBoost, also run ``pip install xgboost``, which needs about 300 MB.

The extra ``classifiers`` contains both. This command installs them, and also vassi if it is
missing:

.. code-block:: bash

   pip install "vassi[classifiers]"

Videos of observations
----------------------

:doc:`vassi.review <guides/reviewing_observations>` shows intervals in a table and plays
their videos. It needs more packages, which the extra ``review`` contains:

.. code-block:: bash

   pip install "vassi[review]"

If you installed vassi from its repository, follow :ref:`build-of-the-review-interface`
instead.

Updates
-------

This command installs the newest version, which your computer compiles again:

.. code-block:: bash

   pip install --upgrade vassi

In a project with uv, the command is ``uv sync --upgrade-package vassi``.

If you installed vassi from its repository on GitHub, first run ``pip uninstall -y vassi``.
Otherwise, ``pip`` keeps the installed state if the version number is the same. To install
the present state of the repository instead of the newest version, repeat the commands under
:ref:`installation-from-the-repository`.

A fixed version
---------------

If you want to repeat an analysis later, note the version of vassi. ``pip freeze`` lists
all packages, with a line such as ``vassi==0.1.0``. This command installs the same version
again:

.. code-block:: bash

   pip install vassi==0.1.0

Removal
-------

``pip uninstall vassi`` removes vassi, and ``uv remove vassi`` removes it from a project.
Most of the space is in the software for the build.

.. _removal-of-the-build-software:

Removal of the build software
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With conda, delete the environment and the packages that conda keeps for the next
installation:

.. code-block:: bash

   conda deactivate
   conda env remove -n vassi
   conda clean --all

If you installed miniforge only for vassi, remove it as well. The first command deletes
the lines that ``conda init`` has written into the startup file of your terminal:

.. code-block:: bash

   conda init --reverse
   rm -rf ~/miniforge3

With apt, delete the virtual environment and the packages that you do not need for
anything else. On Ubuntu 24.04, write ``rustup`` in place of ``cargo``, and also delete
the folder ``~/.rustup``:

.. code-block:: bash

   deactivate
   rm -r ~/vassi-env
   sudo apt remove llvm-22-dev cargo
   sudo apt autoremove

The build also downloads about 300 MB of Rust packages to ``~/.cargo/registry``. You can
delete this folder after the installation.

Problems
--------

For errors during the installation, and for errors with LLVM, read
:ref:`problems-of-the-build`. If the error is in neither list, open an
`issue <https://github.com/pnuehrenberg/vassi/issues>`_ with all of the text that you see
in the terminal.

``No module named 'vassi'``, ``python: command not found``, ``pip: command not found`` or ``error: externally-managed-environment``
   The environment is not active in this terminal. Run ``conda activate vassi`` or
   ``source ~/vassi-env/bin/activate``.

``No module named 'sklearn'``
   Run ``pip install scikit-learn``.

``libEGL.so.1: cannot open shared object file``, or the same with ``libGL.so.1``
   ``vassi.review`` needs these libraries, which a server without a screen often lacks. On
   Ubuntu, run ``sudo apt install libegl1 libgl1``.

``DLL load failed while importing skia``
   ``vassi.review`` needs the C++ library of Microsoft, which some computers with Windows
   lack. Download it from https://aka.ms/vc14/vc_redist.x64.exe and run the file.

``UnicodeEncodeError: 'charmap' codec can't encode characters``
   On Windows, Python writes the output of a script into a file or a pipe with an encoding
   that lacks the lines of the printed tables. Add ``-X utf8`` to the command, for example
   ``python -X utf8 script.py > output.txt``.

.. _problems-of-the-build:

Problems of the build
~~~~~~~~~~~~~~~~~~~~~

If the installation fails, ``pip`` prints a long text. Search it for these messages:

``No suitable version of LLVM was found``
   LLVM is missing, or its version is not 22. With conda, activate the environment and
   run ``llvm-config --version``. If the version does not start with 22, run
   ``conda install -c conda-forge "llvmdev=22.*"``. With apt, the command is
   ``llvm-config-22 --version``, and the package ``llvm-22-dev`` installs it.

``linker `cc` not found``, ``failed to find tool "cc"`` or ``failed to find tool "ar"``
   The C compiler or a part of it is missing. With conda, run
   ``conda install -c conda-forge c-compiler binutils`` and then ``conda activate vassi``
   again. With apt, run ``sudo apt install build-essential``.

``cannot find -lffi``
   The library libffi is missing in the folder of LLVM and in the folders of the system.
   If LLVM comes from conda, run ``conda install -c conda-forge libffi`` in the
   environment with LLVM. With LLVM from a module, take LLVM from conda instead.

``requires rustc 1.88``
   Rust is too old. With conda, run ``conda install -c conda-forge "rust>=1.88"``. With
   ``rustup``, run ``rustup update``. If you do not have Rust at all, you do not see an
   error, because ``pip`` downloads it for the installation.

``No matching distribution found for vassi`` or ``requires a different Python``
   Python is too old, or the computer is not connected to the internet. Run
   ``python --version``. If the version is older than 3.12, create the environment again
   with ``python=3.12``. Otherwise, check the connection. On a cluster, install vassi on
   the login node.

If vassi is installed, but a script fails at an import:

``libLLVM.so.22.1: cannot open shared object file``
   LLVM was removed or moved after the installation of vassi, or it is in a folder that
   the computer does not search. Install LLVM again, or read
   :ref:`llvm-in-another-folder`.

``version `GLIBCXX_3.4.30' not found``
   LLVM comes from conda, but Python does not. LLVM then needs a newer C++ library than
   your system has. Install Python in the same conda environment as LLVM, and vassi again.
