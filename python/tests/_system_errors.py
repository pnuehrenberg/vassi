"""The texts of the operating system in the error messages of Rust."""

import sys

NO_FILE, NO_FOLDER, IS_A_FOLDER = (
    (
        "The system cannot find the file specified. (os error 2)",
        "The system cannot find the path specified. (os error 3)",
        "Access is denied. (os error 5)",
    )
    if sys.platform == "win32"
    else (
        "No such file or directory (os error 2)",
        "No such file or directory (os error 2)",
        "Is a directory (os error 21)",
    )
)
