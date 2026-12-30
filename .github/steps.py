"""Steps of the workflow `tests.yml`, the same on Linux, macOS and Windows.

`test-rust` and `build` need Rust and the conda environments of the workflow.
`check` and `test-python` need only uv. `check-installed` needs a Python with vassi.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ["RUNNER_TEMP"]) / "wheels"
WHEELS = REPO / "dist"
LICENSES = REPO / ".github" / "licenses"
ENVIRONMENT = WORK / "environment"
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
PYTHON = ENVIRONMENT / ("Scripts/python.exe" if WINDOWS else "bin/python")


def run(*command: object, cwd: Path = REPO, **variables: str) -> None:
    """Run a command, and stop with its exit code if it fails."""
    words = [str(word) for word in command]
    print("$", *words, flush=True)
    code = subprocess.run(words, cwd=cwd, env={**os.environ, **variables}).returncode
    if code:
        sys.exit(code)


def output(*command: object, cwd: Path = REPO) -> str:
    words = [str(word) for word in command]
    return subprocess.run(
        words, cwd=cwd, check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout


def conda_folder() -> Path:
    # On Windows, the libraries that are not for Python are in the folder `Library`.
    return Path(sys.prefix) / ("Library" if WINDOWS else "")


def static_llvm(folder: Path) -> dict[str, str]:
    """Copy the static libraries of LLVM into a folder, and return the build settings.

    The folder of conda also contains the shared libraries, which the linker prefers.
    """
    conda = conda_folder()
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "bin").mkdir(parents=True)
    (folder / "lib").mkdir()
    # llvm-config prints the folder in which it is.
    name = "llvm-config.exe" if WINDOWS else "llvm-config"
    _ = shutil.copy(conda / "bin" / name, folder / "bin")
    for package in ("llvm", "llvm-c"):
        _ = shutil.copytree(conda / "include" / package, folder / "include" / package)
    # llvm-sys refers to all targets in these lists, and the linker would keep them all.
    target = "AArch64" if platform.machine().lower() in {"arm64", "aarch64"} else "X86"
    for path in (folder / "include" / "llvm" / "Config").glob("*.def"):
        text = re.sub(
            rf"^LLVM_\w+\((?!{target}\)).*\n", "", path.read_text(), flags=re.M
        )
        _ = path.write_text(text)
    # llvm-config prints the names on the right. LLVM uses libxml2 only for manifests of
    # Windows programs, and the compiled module does not contain it.
    if WINDOWS:
        libraries = {path: path.name for path in conda.glob("lib/LLVM*.lib")}
        libraries |= {
            conda / "lib" / "zlibstatic.lib": "z.lib",
            conda / "lib" / "zstd_static.lib": "zstd.dll.lib",
            conda / "lib" / "xml2.lib": "xml2.lib",
        }
    else:
        libraries = {path: path.name for path in conda.glob("lib/libLLVM*.a")}
        libraries |= {conda / "lib" / name: name for name in ("libz.a", "libzstd.a")}
        if MACOS:
            # llvm-config needs this library to run.
            libraries[conda / "lib" / "libc++.1.dylib"] = "libc++.1.dylib"
        else:
            libraries[conda / "lib" / "libxml2.so"] = "libxml2.so"
            # The C++ library of older systems lacks functions that LLVM calls.
            (cpp,) = conda.glob("lib/gcc/*/*/libstdc++.a")
            libraries[cpp] = "libstdc++.a"
    for source, name in libraries.items():
        _ = shutil.copy(source, folder / "lib" / name)
    flags = "" if WINDOWS else "--cfg static_llvm"
    if sys.platform == "linux":
        compiler = "x86_64-conda-linux-gnu-cc"
        # The default settings of this compiler add the library folder of conda to the
        # folders in which the compiled module looks for libraries. Without them, the
        # linker needs the folder of the C library.
        (specs,) = conda.glob("lib/gcc/*/*/builtin.specs")
        system = output(compiler, "-print-sysroot").strip()
        flags += f" -C linker={compiler} -C link-arg=-specs={specs}"
        flags += f" -C link-arg=-Wl,--sysroot={system}"
    return {
        "LLVM_SYS_221_PREFIX": str(folder),
        "RUSTFLAGS": flags,
        "RUSTDOCFLAGS": flags,
    }


def test_rust() -> None:
    """Run the tests of all crates, with their Python bindings and a static LLVM."""
    settings = static_llvm(WORK / "llvm")
    if not WINDOWS:
        # The tests find the library of Python there.
        library = f" -C link-arg=-Wl,-rpath,{conda_folder() / 'lib'}"
        settings["RUSTFLAGS"] += library
        settings["RUSTDOCFLAGS"] += library
    run(
        *("cargo", "test", "--locked", "--no-fail-fast", "--features", "python"),
        **settings,
    )


def conda_license(package: str, name: str = "*") -> str:
    """Return the text of the license files with this name in a conda package."""
    for path in (Path(sys.prefix) / "conda-meta").glob(f"{package}-*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["name"] == package:
            licenses = Path(record["extracted_package_dir"]) / "info" / "licenses"
            files = sorted(path for path in licenses.rglob(name) if path.is_file())
            if files:
                return "\n\n".join(path.read_text(encoding="utf-8") for path in files)
    raise FileNotFoundError(f"The conda package {package} lacks a license file.")


def license_files(folder: Path) -> list[Path]:
    """Return the license files in a folder and in the folders below it."""
    names = re.compile(r"((un)?licen[cs]e|copying|copyright|notice)(?!.*\.rs$)", re.I)
    return [
        path
        for path in sorted(folder.rglob("*"))
        if names.match(path.name) and path.is_file()
    ]


def is_complete(path: Path) -> bool:
    """Whether a file has the text of a license. Some files only name it."""
    # The texts of all these licenses exclude a warranty.
    return "warrant" in path.read_text(encoding="utf-8").lower()


def section(title: str, text: str) -> str:
    line = "=" * 80
    return f"{line}\n{title}\n{line}\n\n{text}"


def rust_licenses(source: Path) -> str:
    """Return the license texts of the Rust packages for the compiled module.

    These are the packages in the module, the macros that generate code for it, and the
    dependencies of these macros. Packages with the same text share it. Some packages
    lack the text or only name the license. The folder `licenses` beside this file has a
    folder with the texts for each of their repositories. The MIT license in `objc2` and
    the texts in `rust-siphash` are from the commits ee9a7ad and 07a910a. These are
    newer than the packages, because the repositories had only links to the texts
    before.
    """
    host = re.findall(r"^host: (.*)$", output("rustc", "-vV"), re.M)[0]
    metadata = json.loads(
        output(
            *("cargo", "metadata", "--locked", "--format-version=1"),
            *("--manifest-path", source / "crates" / "vassi" / "Cargo.toml"),
            *("--features", "pymodule", "--filter-platform", host),
        )
    )
    packages = {package["id"]: package for package in metadata["packages"]}
    dependencies = {
        node["id"]: [
            dependency["pkg"]
            for dependency in node["deps"]
            # Other kinds are only for the build or for the tests.
            if any(kind["kind"] is None for kind in dependency["dep_kinds"])
        ]
        for node in metadata["resolve"]["nodes"]
    }
    found, todo = set[str](), [metadata["resolve"]["root"]]
    while todo:
        if (package := todo.pop()) not in found:
            found.add(package)
            todo += dependencies[package]
    names = defaultdict[str, list[str]](list)
    for package in sorted(
        (packages[key] for key in found if packages[key]["source"]),
        key=lambda package: (package["name"], package["version"]),
    ):
        name = f"{package['name']} {package['version']}"
        folder = Path(package["manifest_path"]).parent
        files = license_files(folder)
        if not any(is_complete(path) for path in files if path.parent == folder):
            stored = LICENSES / Path(package["repository"] or package["name"]).name
            texts = license_files(stored)
            if not any(is_complete(path) for path in texts):
                sys.exit(
                    f"The Rust package {name} ({package['license']}) lacks a license "
                    f"text. Copy it from {package['repository']} into {stored}."
                )
            files += texts
        for text in {path.read_text(encoding="utf-8").strip(): None for path in files}:
            names[text].append(name)
    return "\n\n".join(section(", ".join(users), text) for text, users in names.items())


def write_licenses(source: Path) -> None:
    """Add the licenses of the libraries in the wheel to the source of vassi.

    LLVM, zstd and libstdc++ contain code of other authors, whose notices are not in the
    license files of conda. The folder `licenses` beside this file has a folder with the
    notices for each of these libraries. Compare them with the source of a new version.
    """
    texts = {
        "LLVM": conda_license("llvmdev"),
        "zlib": conda_license("zlib"),
        "zstd": conda_license("zstd-static"),
        "rust-packages": rust_licenses(source),
    }
    if sys.platform == "linux":
        exception = "share/licenses/libstdc++/RUNTIME.LIBRARY.EXCEPTION"
        texts["libstdc++"] = (conda_folder() / exception).read_text(encoding="utf-8")
    if WINDOWS:
        texts["visual-cpp"] = conda_license("vc14_runtime", "LICENSE.TXT")
    folder = source / "licenses"
    folder.mkdir()
    for name, text in texts.items():
        for notice in sorted((LICENSES / name).glob("*.txt")):
            text += "\n\n" + section(notice.stem, notice.read_text(encoding="utf-8"))
        _ = (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    rust = Path(output("rustc", "--print", "sysroot").strip())
    library = rust / "share" / "doc" / "rust" / "COPYRIGHT-library.html"
    _ = shutil.copy(library, folder / "rust-library.html")
    settings = source / "pyproject.toml"
    line = 'license-files = ["LICENSE"]'
    before, found, after = settings.read_text(encoding="utf-8").partition(line)
    if not found:
        sys.exit(f"pyproject.toml lacks the line: {line}")
    line = 'license-files = ["LICENSE", "licenses/*"]'
    _ = settings.write_text(before + line + after, encoding="utf-8")


def check_libraries(wheel: Path) -> None:
    """Stop if the compiled module needs a library or a folder of this computer.

    On Linux, maturin has already checked the libraries.
    """
    with zipfile.ZipFile(wheel) as archive:
        (name,) = (name for name in archive.namelist() if name.endswith(".so"))
        module = archive.extract(name, WORK / "module")
    settings = output(*(("otool", "-l") if MACOS else ("readelf", "-d")), module)
    if re.search(r"\(R(UN)?PATH\)|LC_RPATH", settings):
        sys.exit(f"{name} looks for libraries in a folder of this computer.")
    if MACOS:
        command = r"cmd LC_(?:LOAD|LOAD_WEAK|REEXPORT)_DYLIB\n.*\n +name (.*) \(offset"
        libraries = re.findall(command, settings)
        print(*libraries, sep="\n")
        system = ("/usr/lib/", "/System/")
        if not libraries or not all(path.startswith(system) for path in libraries):
            sys.exit(f"{name} needs libraries that are not a part of macOS.")


def build() -> None:
    """Build the wheel from the source package in `dist`, and check its libraries."""
    shutil.rmtree(WORK / "source", ignore_errors=True)
    (package,) = WHEELS.glob("vassi-*.tar.gz")
    with tarfile.open(package) as archive:
        archive.extractall(WORK / "source", filter="data")
    (source,) = (WORK / "source").iterdir()
    write_licenses(source)
    built = WORK / "built"
    shutil.rmtree(built, ignore_errors=True)
    run(
        *("maturin", "build", "--release", "--locked", "--strip", "--out", built),
        *("--compatibility", "manylinux_2_28"),
        # On macOS, maturin confuses the C++ library of the system with the copy for
        # llvm-config, and `check_libraries` replaces this check.
        *("--auditwheel", "skip" if MACOS else "check"),
        cwd=source,
        **static_llvm(WORK / "llvm"),
        MACOSX_DEPLOYMENT_TARGET="11.0",
        # The workflow stores this folder for the next run.
        CARGO_TARGET_DIR=str(REPO / "target"),
    )
    (wheel,) = built.glob("*.whl")
    if WINDOWS:
        # The installer of Python does not contain the C++ library MSVCP140.dll.
        run("delvewheel", "repair", "--wheel-dir", WHEELS, wheel)
    else:
        check_libraries(wheel)
        _ = shutil.copy(wheel, WHEELS)
    wheel = built_wheel()
    print(f"{wheel.name}: {wheel.stat().st_size / 1e6:.1f} MB")


def built_wheel() -> Path:
    (wheel,) = WHEELS.glob("*.whl")
    return wheel


def new_environment(python: str, *packages: object) -> None:
    """Install the wheel in `dist` and other packages in a new environment."""
    # Other installations of Python can hide that a library is missing.
    run("uv", "venv", "--clear", "--managed-python", "--python", python, ENVIRONMENT)
    # A package without a wheel would need a compiler.
    run(
        *("uv", "pip", "install", "--python", PYTHON, "--only-binary", ":all:"),
        *(f"vassi[review] @ {built_wheel().as_uri()}", *packages),
    )


def finds_library(name: str) -> bool:
    try:
        _ = ctypes.CDLL(name)
    except OSError:
        return False
    return True


@contextmanager
def without_visual_cpp() -> Iterator[None]:
    """Hide the C++ library of Visual Studio on Windows, which many computers lack."""
    if not WINDOWS:
        yield
        return
    folder = Path(os.environ["SYSTEMROOT"]) / "System32"
    # The files with `clr` belong to .NET, which is a part of Windows.
    files = [path for path in folder.glob("msvcp140*.dll") if "clr" not in path.name]
    for path in files:
        _ = path.rename(path.with_suffix(".hidden"))
    try:
        if finds_library("msvcp140.dll"):
            sys.exit("Windows finds msvcp140.dll in another folder.")
        yield
    finally:
        for path in files:
            _ = path.with_suffix(".hidden").rename(path)


def check(*versions: str) -> None:
    """Check the wheel with these versions of Python, each in a new environment."""
    for version in versions:
        new_environment(version, "scikit-learn")
        check_installed(PYTHON)


def check_installed(python: Path | str = sys.executable) -> None:
    """Run the check of the installation page and the example of the README."""
    page = (REPO / "docs" / "installation.rst").read_text(encoding="utf-8")
    code, expected = re.findall(
        r"^\.\. code-block:: (?:python|text)\n\n((?:   .*\n|\n)+)",
        page[page.index(".. _check:") :],
        re.M,
    )[:2]
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"^```python\n(.*?)^```$", readme, re.M | re.S)
    # Another folder than the repository, which contains the source of vassi
    with without_visual_cpp():
        command = re.sub("^   ", "", code, flags=re.M)
        printed = output(python, "-c", command, cwd=WORK)
        print(printed)
        if printed.strip() != expected.strip():
            sys.exit("The check of the installation page printed another text.")
        run(python, "-X", "utf8", "-c", example, cwd=WORK)
    # skia-python, which vassi.review imports, needs the hidden library.
    run(python, "-c", "import vassi.review", cwd=WORK)


def test_python(python: str) -> None:
    """Run the Python tests with the files of the wheel."""
    # The tests and the processes that they start import vassi from the repository.
    repository = WORK / "repository"
    run("git", "clone", "--quiet", REPO, repository)
    shutil.rmtree(repository / "python" / "vassi")
    with zipfile.ZipFile(built_wheel()) as archive:
        archive.extractall(repository / "python")

    new_environment(python)
    # Only the linter needs the stubs.
    without = ("vassi", "microsoft-python-type-stubs")
    requirements = WORK / "requirements.txt"
    run(
        *("uv", "export", "--quiet", "--locked", "--no-hashes", "--all-groups"),
        *("--all-extras", "--output-file", requirements),
        *(f"--no-emit-package={name}" for name in without),
    )
    run(
        *("uv", "pip", "install", "--python", PYTHON, "-r", requirements),
        *("pytest-xdist==3.8.0", "pytest-timeout==2.4.0"),
    )
    pytest = (PYTHON, "-m", "pytest", "--timeout=300")
    # The names of these tests contain addresses, which differ between processes.
    descriptions = "python/tests/test_optimization_descriptions.py"
    run(
        *(*pytest, "-n", "4", "--dist=loadfile", f"--ignore={descriptions}"),
        cwd=repository,
    )
    run(*pytest, descriptions, cwd=repository)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    command, *arguments = sys.argv[1:]
    {
        "test-rust": test_rust,
        "build": build,
        "check": check,
        "check-installed": check_installed,
        "test-python": test_python,
    }[command](*arguments)
