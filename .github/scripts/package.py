#!/usr/bin/env python3
"""Package portable TWIST CLI + GUI executables and runtime libraries into release archives."""

import argparse
import os
import pathlib
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile


def read_cmake_version(repo_root: pathlib.Path) -> str:
    cmake_file = repo_root / "CMakeLists.txt"
    if cmake_file.exists():
        match = re.search(r"project\s*\(\s*twist.*?VERSION\s+([0-9.]+)", cmake_file.read_text(), re.DOTALL)
        if match:
            return match.group(1)
    return "dev"


def normalize_arch(raw_arch: str) -> str:
    arch = raw_arch.lower()
    if arch in ("x86_64", "amd64"):
        return "x86_64"
    if arch in ("arm64", "aarch64"):
        return "arm64"
    return arch


def run_cmd(cmd: list[str], cwd: pathlib.Path | None = None, env: dict | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
    return result.stdout


def write_readme(stage_dir: pathlib.Path, os_name: str, version: str) -> None:
    if os_name == "macos":
        text = f"""TWIST {version} (macOS)
======================

GUI:
  Double-click TWIST.app to launch the graphical interface.

  Note on first launch (macOS Gatekeeper):
  Because this release is not signed with a paid Apple Developer certificate,
  macOS may show a security warning the first time you open it. To allow it:
    1. Right-click TWIST.app -> Open (or go to System Settings -> Privacy & Security -> Open Anyway), OR
    2. Run in Terminal:  xattr -cr TWIST.app

CLI:
  Run ./twist from this folder, or add TWIST.app/Contents/MacOS to your PATH.
  To launch the GUI from the CLI, run:  twist gui

Optional Python plotting (CLI `visualize` / `plot` commands):
  TWIST uses `python3` from your PATH (with matplotlib and h5py installed).
  You can override which Python to use by setting TWIST_PYTHON_PATH.
"""
    elif os_name == "linux":
        text = f"""TWIST {version} (Linux)
======================

GUI:
  Run ./twist-gui (or double-click twist-gui in your file manager).

CLI:
  Run ./twist from this folder, or add this folder to your PATH.
  To launch the GUI from the CLI, run:  twist gui

  Note: Keep the `lib/` folder alongside `twist` and `twist-gui`.

Optional Python plotting (CLI `visualize` / `plot` commands):
  TWIST uses `python3` from your PATH (with matplotlib and h5py installed).
  You can override which Python to use by setting TWIST_PYTHON_PATH.
"""
    else:
        text = f"""TWIST {version} (Windows)
========================

GUI:
  Double-click twist-gui.exe to launch the graphical interface.

CLI:
  Run twist.exe from PowerShell or Command Prompt (or add this folder to your PATH).
  To launch the GUI from the CLI, run:  twist.exe gui

  Note: Keep all `.dll` files in the same folder as `twist.exe` and `twist-gui.exe`.

Optional Python plotting (CLI `visualize` / `plot` commands):
  TWIST uses `python` / `python3` from your PATH (with matplotlib and h5py installed).
  You can override which Python to use by setting TWIST_PYTHON_PATH.
"""
    (stage_dir / "README.txt").write_text(text)


# ---------------------------------------------------------------------------
# macOS
# ---------------------------------------------------------------------------

def macos_otool_deps(path: pathlib.Path) -> list[str]:
    out = run_cmd(["otool", "-L", str(path)])
    deps = []
    for line in out.splitlines()[1:]:
        dep = line.strip().split(" (", 1)[0].strip()
        if dep:
            deps.append(dep)
    return deps


def macos_rpaths(path: pathlib.Path) -> list[str]:
    out = run_cmd(["otool", "-l", str(path)])
    rpaths = []
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if "cmd LC_RPATH" in line:
            for j in range(i + 1, min(i + 6, len(lines))):
                m = re.search(r"path\s+(.+?)\s+\(offset", lines[j])
                if m:
                    rpaths.append(m.group(1))
                    break
    return rpaths


def is_macos_system_lib(dep: str) -> bool:
    return dep.startswith("/System/Library/") or dep.startswith("/usr/lib/")


def resolve_macos_dylib(dep: str, owner_src: pathlib.Path, extra_search_dirs: list[pathlib.Path]) -> pathlib.Path:
    if dep.startswith("/"):
        p = pathlib.Path(dep)
        if p.exists():
            return p

    rel_name = dep
    if dep.startswith("@rpath/"):
        rel_name = dep[len("@rpath/"):]
    elif dep.startswith("@loader_path/"):
        rel_name = dep[len("@loader_path/"):]
    elif dep.startswith("@executable_path/"):
        rel_name = dep[len("@executable_path/"):]

    search_dirs = [
        owner_src.parent,
        owner_src.resolve().parent,
        *extra_search_dirs,
        pathlib.Path("/opt/homebrew/opt/gcc/lib/gcc/current"),
        pathlib.Path("/usr/local/opt/gcc/lib/gcc/current"),
        pathlib.Path("/opt/homebrew/opt/libomp/lib"),
        pathlib.Path("/usr/local/opt/libomp/lib"),
        pathlib.Path("/opt/homebrew/lib"),
        pathlib.Path("/usr/local/lib"),
    ]
    for d in search_dirs:
        candidate = d / rel_name
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not resolve macOS dylib '{dep}' referenced by {owner_src}")


def package_macos(bin_dir: pathlib.Path, out_dir: pathlib.Path, version: str, arch: str) -> pathlib.Path:
    bundle_name = f"twist-{version}-macos-{arch}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = pathlib.Path(tmp)
        stage_dir = tmp_root / bundle_name
        app_dir = stage_dir / "TWIST.app"
        macos_dir = app_dir / "Contents" / "MacOS"
        lib_dir = macos_dir / "lib"
        lib_dir.mkdir(parents=True)

        # Copy executables
        exec_names = ["twist", "twist-gui"]
        copied_execs: list[tuple[pathlib.Path, pathlib.Path]] = []
        for name in exec_names:
            src = bin_dir / name
            if src.exists():
                dst = macos_dir / name
                shutil.copy2(src, dst)
                dst.chmod(0o755)
                copied_execs.append((src, dst))
        if not copied_execs:
            raise FileNotFoundError(f"No twist executables found in {bin_dir}")

        # Write Info.plist
        min_macos = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "14.0")
        info_plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>twist-gui</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.vlovero.twist</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>TWIST</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{version}</string>
    <key>CFBundleVersion</key>
    <string>{version}</string>
    <key>LSMinimumSystemVersion</key>
    <string>{min_macos}</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
"""
        (app_dir / "Contents" / "Info.plist").write_text(info_plist)

        # Collect search rpaths from original executables
        base_search_dirs: list[pathlib.Path] = []
        for src, _ in copied_execs:
            for rp in macos_rpaths(src):
                if rp.startswith("/"):
                    base_search_dirs.append(pathlib.Path(rp))

        # Recursively discover and bundle non-system dylibs
        # queue holds (src_macho_path, dst_macho_path, is_executable)
        queue: list[tuple[pathlib.Path, pathlib.Path, bool]] = [(s, d, True) for s, d in copied_execs]
        bundled_dylibs: dict[str, pathlib.Path] = {}  # basename -> dst path
        changes: list[tuple[pathlib.Path, str, str]] = []

        while queue:
            src_obj, dst_obj, is_exec = queue.pop(0)
            obj_rpaths = [pathlib.Path(rp) for rp in macos_rpaths(src_obj) if rp.startswith("/")]
            for dep in macos_otool_deps(src_obj):
                if is_macos_system_lib(dep):
                    continue
                # Skip a dylib's own install name (first entry in otool -L for dylibs)
                if not is_exec and os.path.basename(dep) == dst_obj.name:
                    continue

                resolved = resolve_macos_dylib(dep, src_obj, obj_rpaths + base_search_dirs)
                dep_basename = os.path.basename(dep)
                if dep_basename not in bundled_dylibs:
                    dylib_dst = lib_dir / dep_basename
                    shutil.copy2(resolved, dylib_dst)
                    dylib_dst.chmod(0o755)
                    bundled_dylibs[dep_basename] = dylib_dst
                    queue.append((resolved, dylib_dst, False))

                new_ref = f"@executable_path/lib/{dep_basename}" if is_exec else f"@loader_path/{dep_basename}"
                changes.append((dst_obj, dep, new_ref))

        # Rewrite dylib IDs and install names
        for basename, dylib_dst in bundled_dylibs.items():
            run_cmd(["install_name_tool", "-id", f"@loader_path/{basename}", str(dylib_dst)])

        for dst_obj, old_ref, new_ref in changes:
            if old_ref != new_ref:
                run_cmd(["install_name_tool", "-change", old_ref, new_ref, str(dst_obj)])

        # Ad-hoc sign all modified Mach-O binaries (required on Apple Silicon)
        for dylib_dst in bundled_dylibs.values():
            run_cmd(["codesign", "--force", "--sign", "-", str(dylib_dst)])
        for _, exec_dst in copied_execs:
            run_cmd(["codesign", "--force", "--sign", "-", str(exec_dst)])
        run_cmd(["codesign", "--force", "--sign", "-", str(app_dir)])

        # Verify zero non-system external dylib references remain
        for obj in [*[d for _, d in copied_execs], *bundled_dylibs.values()]:
            for dep in macos_otool_deps(obj):
                allowed = (
                    is_macos_system_lib(dep)
                    or dep.startswith("@executable_path/")
                    or dep.startswith("@loader_path/")
                )
                if not allowed:
                    raise RuntimeError(f"Unbundled dylib dependency '{dep}' remains in {obj}")

        # Smoke test CLI
        run_cmd([str(macos_dir / "twist"), "--help"])

        # Create convenient top-level symlink for CLI
        (stage_dir / "twist").symlink_to(pathlib.Path("TWIST.app/Contents/MacOS/twist"))
        write_readme(stage_dir, "macos", version)

        archive_path = out_dir / f"{bundle_name}.zip"
        if archive_path.exists():
            archive_path.unlink()
        run_cmd(["zip", "-ry", str(archive_path.resolve()), bundle_name], cwd=tmp_root)
        return archive_path


# ---------------------------------------------------------------------------
# Linux
# ---------------------------------------------------------------------------

LINUX_BUNDLE_PREFIXES = ("libgfortran.", "libquadmath.", "libgomp.", "libomp.")


def linux_ldd_deps(path: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    out = run_cmd(["ldd", str(path)])
    deps = []
    for line in out.splitlines():
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        soname = left.strip()
        right = right.strip()
        if right.startswith("not found"):
            raise RuntimeError(f"Missing shared library '{soname}' required by {path}")
        lib_path = right.split(" (", 1)[0].strip()
        if lib_path:
            deps.append((soname, pathlib.Path(lib_path)))
    return deps


def package_linux(bin_dir: pathlib.Path, out_dir: pathlib.Path, version: str, arch: str) -> pathlib.Path:
    bundle_name = f"twist-{version}-linux-{arch}"
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = pathlib.Path(tmp) / bundle_name
        lib_dir = stage_dir / "lib"
        lib_dir.mkdir(parents=True)

        copied_execs: list[pathlib.Path] = []
        for name in ("twist", "twist-gui"):
            src = bin_dir / name
            if src.exists():
                dst = stage_dir / name
                shutil.copy2(src, dst)
                dst.chmod(0o755)
                copied_execs.append(dst)
        if not copied_execs:
            raise FileNotFoundError(f"No twist executables found in {bin_dir}")

        # Collect Fortran / OpenMP compiler runtime libs (leave glibc, libstdc++, X11, GL on host)
        bundled: dict[str, pathlib.Path] = {}
        queue: list[pathlib.Path] = list(copied_execs)
        while queue:
            obj = queue.pop(0)
            for soname, lib_path in linux_ldd_deps(obj):
                if soname.startswith(LINUX_BUNDLE_PREFIXES) and soname not in bundled:
                    dst = lib_dir / soname
                    shutil.copy2(lib_path, dst)
                    dst.chmod(0o755)
                    bundled[soname] = dst
                    queue.append(dst)

        # Set $ORIGIN rpath so binaries find ./lib without LD_LIBRARY_PATH
        for exe in copied_execs:
            run_cmd(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN/lib", str(exe)])
        for lib_dst in bundled.values():
            run_cmd(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN", str(lib_dst)])

        # Smoke test CLI
        run_cmd([str(stage_dir / "twist"), "--help"])

        write_readme(stage_dir, "linux", version)

        archive_path = out_dir / f"{bundle_name}.tar.gz"
        if archive_path.exists():
            archive_path.unlink()
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(stage_dir, arcname=bundle_name)
        return archive_path


# ---------------------------------------------------------------------------
# Windows (MSYS2 UCRT64)
# ---------------------------------------------------------------------------

def is_windows_system_dll(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return (
        norm.startswith("/c/windows/")
        or norm.startswith("c:/windows/")
        or "/system32/" in norm
        or "/syswow64/" in norm
    )


def windows_ldd_deps(path: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    out = run_cmd(["ldd", str(path)])
    deps = []
    for line in out.splitlines():
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        dll_name = left.strip()
        right = right.strip()
        if right.startswith("not found"):
            raise RuntimeError(f"Missing DLL '{dll_name}' required by {path}")
        dll_path = right.split(" (", 1)[0].strip()
        if not dll_path or is_windows_system_dll(dll_path):
            continue
        if shutil.which("cygpath") is not None:
            dll_path = run_cmd(["cygpath", "-w", dll_path]).strip()
        deps.append((dll_name, pathlib.Path(dll_path)))
    return deps


def package_windows(bin_dir: pathlib.Path, out_dir: pathlib.Path, version: str, arch: str) -> pathlib.Path:
    bundle_name = f"twist-{version}-windows-{arch}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = pathlib.Path(tmp)
        stage_dir = tmp_root / bundle_name
        stage_dir.mkdir(parents=True)

        copied_execs: list[pathlib.Path] = []
        for name in ("twist.exe", "twist-gui.exe"):
            src = bin_dir / name
            if src.exists():
                dst = stage_dir / name
                shutil.copy2(src, dst)
                copied_execs.append(dst)
        if not copied_execs:
            raise FileNotFoundError(f"No twist executables found in {bin_dir}")

        # Recursively copy all non-Windows (MSYS2/MinGW) DLLs next to the executables
        bundled: dict[str, pathlib.Path] = {}
        queue: list[pathlib.Path] = list(copied_execs)
        while queue:
            obj = queue.pop(0)
            for dll_name, dll_path in windows_ldd_deps(obj):
                key = dll_name.lower()
                if key not in bundled:
                    dst = stage_dir / dll_path.name
                    shutil.copy2(dll_path, dst)
                    bundled[key] = dst
                    queue.append(dst)

        # Smoke test CLI with a clean Windows PATH (no MSYS2) to prove it is self-contained
        clean_env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"), "PATH": r"C:\Windows\System32;C:\Windows"}
        run_cmd([str(stage_dir / "twist.exe"), "--help"], env=clean_env)

        write_readme(stage_dir, "windows", version)

        archive_path = out_dir / f"{bundle_name}.zip"
        if archive_path.exists():
            archive_path.unlink()
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(stage_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(tmp_root))
        return archive_path


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    sys_name = platform.system().lower()
    default_os = {"darwin": "macos", "linux": "linux", "windows": "windows"}.get(sys_name, sys_name)

    parser = argparse.ArgumentParser(description="Package portable TWIST binaries for distribution")
    parser.add_argument("--bin-dir", type=pathlib.Path, default=repo_root / "build" / "bin")
    parser.add_argument("--out-dir", type=pathlib.Path, default=repo_root / "dist")
    parser.add_argument("--version", default=read_cmake_version(repo_root))
    parser.add_argument("--os", dest="os_name", choices=("macos", "linux", "windows"), default=default_os)
    parser.add_argument("--arch", default=normalize_arch(platform.machine()))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.os_name == "macos":
        archive = package_macos(args.bin_dir, args.out_dir, args.version, args.arch)
    elif args.os_name == "linux":
        archive = package_linux(args.bin_dir, args.out_dir, args.version, args.arch)
    else:
        archive = package_windows(args.bin_dir, args.out_dir, args.version, args.arch)

    print(f"Created release archive: {archive}")


if __name__ == "__main__":
    main()
