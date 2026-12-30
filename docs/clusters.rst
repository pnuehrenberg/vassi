.. meta::
   :description: vassi on a computing cluster, with the installation on the login node, a SLURM job, and several processes with MPI.

Computing clusters
==================

On a computing cluster, also called an HPC cluster, you log in to one computer, the login
node, and send your scripts as jobs to others, the compute nodes. You do not have
administrator rights, and compute nodes often cannot download anything. Install vassi on
the login node, in your home folder.

Installation on the login node
------------------------------

Run ``ldd --version``. The first line ends with the version of glibc, the C library of the
system. Then run ``uname -m``. It prints ``aarch64`` if the cluster has an ARM processor. With
an older version than 2.28, or with an ARM processor, follow :ref:`build-with-modules`. With
version 2.28 or later, for example on Rocky Linux 8, follow these steps:

1. `Install uv <https://docs.astral.sh/uv/getting-started/installation/#standalone-installer>`_ with the command for Linux.
   Then log out and log in again. If you use conda, run the commands under
   :ref:`installation-with-conda`, which need about 2 GB, and continue with step 4.

2. Check the free space in your home folder. The installation needs about 1 GB. If your home
   folder is too small, use a larger folder that is not deleted regularly. In this case, run
   these two lines, and also write them into the file :ref:`env.sh <env-sh>`:

   .. code-block:: bash

      export UV_CACHE_DIR=/path/to/large/folder/uv-cache
      export UV_PYTHON_INSTALL_DIR=/path/to/large/folder/uv-python

   Then go to the larger folder with ``cd /path/to/large/folder``.

3. Run the commands under :ref:`installation-with-uv`.

4. Run the :ref:`check <check>`.

.. _env-sh:

A file for the modules and the environment
------------------------------------------

A job starts without the environment and without your modules. Write the command that
activates the environment into a file ``env.sh`` in your home folder. For a project with uv,
this is:

.. code-block:: bash

   source ~/my-project/.venv/bin/activate

If your project is in another folder, replace ``~/my-project`` by its path.

With conda, the file is:

.. code-block:: bash

   . ~/miniforge3/etc/profile.d/conda.sh
   conda activate vassi

If you use modules, write their ``module load`` lines first. With a module for Python and a
virtual environment, the file is for example:

.. code-block:: bash

   module load python/3.12
   source ~/vassi-env/bin/activate

A module for Python has to be loaded in every job. After a build from source, this is also the
case for a module for LLVM, because vassi needs it when a script runs.

After you log in, run ``source ~/env.sh``. The jobs below do the same. ``python`` then starts
the Python of the environment, also without ``uv run``.

A SLURM job
-----------

Save this as ``job.sh``, next to your script, and set the numbers that your script needs:

.. code-block:: bash

   #!/bin/bash -l
   #SBATCH --job-name=vassi
   #SBATCH --output=vassi.%j.out
   #SBATCH --ntasks=1
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=32G
   #SBATCH --time=02:00:00

   source ~/env.sh
   python my_script.py

``sbatch job.sh`` sends the job. SLURM writes the output of the script to the file
``vassi.<number>.out``. Your cluster can require further lines, such as an account or a
partition. Its documentation lists them.

Several processes with MPI
--------------------------

The search for settings in :mod:`vassi.optimization` can run on several nodes at the same
time. For this, ``mpiexec`` starts your script several times, and the package mpi4py
connects the copies. You need this only for a search that is too slow on one node.

mpi4py uses the MPI library of the cluster. Load its module, and install mpi4py on the
login node, in the folder of your project:

.. code-block:: bash

   module load openmpi
   uv add mpi4py

In another active environment, the last command is ``pip install mpi4py``. The name of the
module can be different. ``module avail mpi`` lists the modules. Add the line with
``module load`` to ``env.sh``. Without the module, ``import mpi4py.MPI`` raises
``RuntimeError: cannot load MPI library``, or an ``ImportError`` that names the library.

Save these lines as ``check_mpi.py``. They print the index of each process, the number of
processes, and the number of processors that the process can use:

.. code-block:: python

   import os

   from vassi.optimization import Environment

   env = Environment(require_mpi=True)
   print(env.rank, "of", env.size, "with", len(os.sched_getaffinity(0)), "processors")

In the job, ask for several tasks, one for each process, and start the script with
``mpiexec``. This job runs two processes with four processors each:

.. code-block:: bash

   #!/bin/bash -l
   #SBATCH --job-name=vassi-mpi
   #SBATCH --output=vassi-mpi.%j.out
   #SBATCH --nodes=1
   #SBATCH --ntasks-per-node=2
   #SBATCH --cpus-per-task=4
   #SBATCH --mem=32G
   #SBATCH --time=02:00:00

   source ~/env.sh
   mpiexec --map-by slot:PE=$SLURM_CPUS_PER_TASK python check_mpi.py

.. code-block:: text

   1 of 2 with 8 processors
   0 of 2 with 8 processors

The processors are 8 and not 4 if every core counts as two, as on the computer of this
example. The option ``--map-by`` is for Open MPI. Without it, each of the two processes can
use only one core. For another MPI library, look into the documentation of the cluster.

If the numbers are right, replace ``check_mpi.py`` by your script. With a larger number
for ``--nodes``, the processes run on several nodes. Before that, read "Several computers"
in :doc:`guides/searching_for_settings`. That section names the process that has to write
the files, and the folder that all nodes have to share.
