.. meta::
   :description: The build of vassi from its source code with Rust, LLVM and a C compiler, for other computers and for changes to vassi.

Build from source
=================

You need this page only in these cases:

- Your computer is not in the list under :ref:`supported-computers`.
- You want to install version 0.1.0, which exists only as source code, and only for Linux.
- You want to install the present state of the repository, or change vassi.

The commands on this page install the newest version. For version 0.1.0, write
``vassi==0.1.0`` in place of ``vassi``. For the repository, follow
:ref:`installation-from-the-repository`.

``pip`` or uv downloads the source code of vassi. Your computer then compiles it
into runnable code. This build was tested on Ubuntu 24.04 and 26.04 and on Rocky Linux 8 and 9,
with a processor from Intel or AMD. It was not tested on macOS or on ARM processors.

The build takes 4 to 6 minutes on a desktop computer with an Intel i9-9900X, and up to
2.2 GB of memory. It needs Python 3.12 or later and this software:

- **Rust** 1.88 or later. A part of vassi is written in this language, and Rust compiles it.
- **A C compiler**, which Rust uses to put the compiled parts together.
- **LLVM 22**, a library that compiles code. vassi needs it for the build, and later to
  compile the features that your scripts define. Do not remove LLVM after the installation.

An update with ``pip install --upgrade vassi`` compiles vassi again, and needs all of this
software.

There are two ways to get this software on your own computer. If you are not sure, use
conda. It does not need administrator rights, and it puts everything into one folder that
you can delete. For a computing cluster, or for Linux with a version of glibc before 2.28,
read :ref:`build-with-modules`.

.. _build-with-conda:

Build with conda
----------------

This way needs about 6 GB of free disk space.

1. Install Miniforge, which contains the command ``conda``. If you already have conda, for
   example from Anaconda or Miniconda, continue with step 2. Otherwise, open the app "Terminal"
   and run:

   .. code-block:: bash

      curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
      bash Miniforge3-$(uname)-$(uname -m).sh -b -p ~/miniforge3
      ~/miniforge3/bin/conda init bash zsh

   Then close the terminal and open a new one. If the command ``curl`` is missing, write
   ``wget`` in place of ``curl -L -O``. The line in which you type now starts with ``(base)``.

2. Create an environment with the software for the build. On Linux, run:

   .. code-block:: bash

      conda create -n vassi --override-channels -c conda-forge python=3.12 rust "llvmdev=22.*" c-compiler binutils

   On macOS, first install the command line tools of Apple:

   .. code-block:: bash

      xcode-select --install

   Confirm the installation in the window that opens, and wait until it is done. You can skip
   this if the command prints ``already installed``. Then run:

   .. code-block:: bash

      conda create -n vassi --override-channels -c conda-forge python=3.12 rust "llvmdev=22.*" c-compiler

   conda lists the packages and asks ``Proceed ([y]/n)?``. Press Enter. All packages come
   from conda-forge, even if your conda is set up for other sources.

3. Activate the environment. The line now starts with ``(vassi)``. Do this again in every
   new terminal in which you use vassi.

   .. code-block:: bash

      conda activate vassi

4. Install vassi, and scikit-learn for the classifiers. ``pip`` prints
   ``Building wheel for vassi (pyproject.toml): still running...`` while it compiles.

   .. code-block:: bash

      pip install vassi scikit-learn

5. Run the :ref:`check <check>`.

.. _build-with-apt:

Build with apt
--------------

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

2. Create a virtual environment, a folder for Python packages, and activate it. Do the second
   line again in every new terminal in which you use vassi.

   .. code-block:: bash

      python3 -m venv ~/vassi-env
      source ~/vassi-env/bin/activate

3. Install vassi, and scikit-learn for the classifiers:

   .. code-block:: bash

      pip install vassi scikit-learn

4. Run the :ref:`check <check>`.

.. _build-with-modules:

Build with the modules of a cluster
-----------------------------------

This section is for clusters with a version of glibc before 2.28 or with an ARM processor,
and for an installation from the repository. The build was not tested with such a glibc or
processor. On other clusters, follow :doc:`clusters`, which does not need a build.

The newest versions of numpy, scipy and scikit-learn do not have compiled packages for systems
with a version of glibc before 2.28. On these systems, write ``pip install --prefer-binary`` in
place of ``pip install`` in all commands. ``pip`` then installs the newest versions that have a
compiled package.

Most clusters provide software as modules, which you activate with ``module load``. Use the
modules that fit, and install the rest with conda. If no module fits, follow all steps
under :ref:`build-with-conda`.

Work on the login node. The build needs about 6 GB in your home folder. If your home folder is
too small, use a larger folder that is not deleted regularly. Replace ``~/miniforge3`` or
``~/vassi-env`` in all commands by a folder there. Directly before ``pip install``, also move the
downloads:

.. code-block:: bash

   export PIP_CACHE_DIR=/path/to/large/folder/pip
   export CARGO_HOME=/path/to/large/folder/cargo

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
   install it with step 1 under :ref:`build-with-conda`. To open a new terminal, log out and
   log in again. These commands are for Rust and the C compiler from modules, and Python and
   LLVM from conda. If LLVM comes from conda, take Python from conda too, even if there is a
   module for it:

   .. code-block:: bash

      conda create -y -n vassi --override-channels -c conda-forge python=3.12 "llvmdev=22.*"
      conda activate vassi

   In other cases, change the list of packages:

   - Without a module for Rust, add ``rust``.
   - Without a module for the C compiler, add ``c-compiler binutils``.
   - With LLVM from a module, leave out ``"llvmdev=22.*"``, and set the variables in
     :ref:`llvm-in-another-folder`. ``llvm-config --prefix`` prints the folder.
   - With LLVM and Python from modules, you do not need conda. Create and activate a
     virtual environment as in step 2 under :ref:`build-with-apt`, and set the variables for
     LLVM as well.

4. Install vassi, and scikit-learn for the classifiers. The first command prints the path
   of the Rust that compiles vassi. The build uses all processors that it finds. To use
   only four, first run ``export CARGO_BUILD_JOBS=4``. If your cluster does not allow long
   commands on the login node, run the build in a job on a node with access to the
   internet.

   .. code-block:: bash

      command -v rustc
      pip install vassi scikit-learn

5. Run the :ref:`check <check>`, and write the modules into the file :ref:`env.sh <env-sh>`.

Build in a project with uv
--------------------------

Get the software in one of the ways above. If you chose conda, activate its environment, and
create a new project with the Python from conda. The LLVM from conda does not work with every
other Python:

.. code-block:: bash

   uv init --bare --python "$CONDA_PREFIX/bin/python" my-build
   cd my-build
   uv venv --python "$CONDA_PREFIX/bin/python"

Then add vassi with ``uv add vassi scikit-learn``.

.. _llvm-in-another-folder:

LLVM in another folder
----------------------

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
--------------------------------

The repository on GitHub can contain changes that are not in the newest version yet. To
install its present state, get the software for the build in one of the ways above, and
activate the environment. ``pip`` also needs git, which ``conda install -c conda-forge git`` or
``sudo apt install git`` installs. Then run:

.. code-block:: bash

   pip uninstall -y vassi
   pip install git+https://github.com/pnuehrenberg/vassi.git

The line for vassi in the output of ``pip freeze`` then ends with ``@`` and the id of the
commit, a state of the repository. To install this state again, use the same two commands,
and add ``@`` and the id to the end of the second one.

To return to the newest version, run ``pip uninstall -y vassi`` and then ``pip install vassi``.
Without the first command, ``pip`` keeps the installed state if the version number is the same.

Installation from a clone
-------------------------

This section is for people who want to change vassi. Get the software in one of the ways
above, and activate the environment. You also need git, and the tests need ``ffmpeg`` and,
with apt, ``python3-dev``. Install them with ``conda install -c conda-forge git ffmpeg`` or
``sudo apt install git python3-dev ffmpeg``. On macOS, the version of XGBoost in ``uv.lock``
also needs the library ``libomp``. ``brew install libomp`` installs it, with the command
``brew`` of `Homebrew <https://brew.sh>`_. Then run:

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
  the code, and runs the tests in Rust and Python. Run it before you commit.
- ``just docs`` builds these pages. Open ``docs/_build/index.html`` in a browser.

These two commands build vassi without optimization, which takes less time. The next
``uv sync`` or ``uv run`` builds it with optimization again.

The Rust code is in ``crates/``, the Python package with its stubs and tests in
``python/``, this documentation in ``docs/``, and the generator for signatures and
docstrings in ``tooling/``.

.. _interface-build:

Build of the review interface
-----------------------------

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

Removal
-------

If you built vassi with conda, delete the environment, and the packages that conda keeps for the
next installation:

.. code-block:: bash

   conda deactivate
   conda env remove -n vassi
   conda clean --all

If you installed Miniforge only for vassi, remove it as well. The first command deletes the
lines that ``conda init`` has written into the startup files of your terminal:

.. code-block:: bash

   conda init --reverse bash zsh
   rm -rf ~/miniforge3

A virtual environment is the folder ``vassi-env`` in your user folder. Close the terminal and
delete the folder.

.. _removal-of-the-build-software:

Removal of the build software
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your computer compiled vassi, vassi needs LLVM as long as you use it. A compiled package does
not. After an :ref:`update <updates>` to a compiled package, you can remove the software and keep
vassi. With conda, activate the environment and run:

.. code-block:: bash

   conda remove rust llvmdev c-compiler binutils
   conda clean --all

Leave out the packages that you did not install with conda. With apt, remove the packages that
you do not need for anything else. On Ubuntu 24.04, write ``rustup`` in place of ``cargo``, and
also delete the folder ``~/.rustup``:

.. code-block:: bash

   sudo apt remove llvm-22-dev cargo
   sudo apt autoremove

The build also downloads about 300 MB of Rust packages to ``~/.cargo/registry``. You can
delete this folder after the installation.

.. _build-problems:

Problems of the build
---------------------

If your computer is in the list under :ref:`supported-computers`, first read the entry
``Failed to build`` under :ref:`problems`. If the build fails, ``pip`` or uv prints a
long text. Search it for these messages:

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

``conda: command not found`` or ``command not found: conda``
   Close the terminal and open a new one. If the error remains, repeat step 1 under
   :ref:`build-with-conda`.

If vassi is installed, but a script fails at an import:

``libLLVM.so.22.1: cannot open shared object file``
   LLVM was removed or moved after the installation of vassi, or it is in a folder that
   the computer does not search. If your computer is in the list under
   :ref:`supported-computers`, follow :ref:`updates`. Otherwise, install LLVM again, or read
   :ref:`llvm-in-another-folder`.

``version `GLIBCXX_3.4.30' not found``
   LLVM comes from conda, but Python does not. LLVM then needs a newer C++ library than
   your system has. Install Python in the same conda environment as LLVM, and vassi again.
