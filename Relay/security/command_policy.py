"""Command risk classification and quote-aware parser (Section 9.2 & Harness Phase 5.4)."""

from __future__ import annotations

import fnmatch
import re
import shlex
from enum import Enum
from pathlib import PurePosixPath
from typing import List, Optional, Tuple


class CommandRisk(Enum):
    READ_ONLY = "read_only"
    MUTATION = "mutation"
    NETWORK = "network"
    DESTRUCTIVE = "destructive"
    PRIVILEGED = "privileged"
    UNKNOWN = "unknown"


RISK_PRIORITY = [
    CommandRisk.PRIVILEGED,
    CommandRisk.DESTRUCTIVE,
    CommandRisk.NETWORK,
    CommandRisk.UNKNOWN,
    CommandRisk.MUTATION,
    CommandRisk.READ_ONLY,
]

READ_ONLY_PATTERNS = [
    "ls", "ls *", "dir", "dir *", "pwd", "cd *", "echo", "echo *", "sort", "sort *",
    "uniq", "uniq *", "cut *", "basename *", "dirname *", "date", "date *", "env",
    "cat *", "head *", "tail *", "wc *", "file *", "which *", "where *",
    "grep *", "rg *", "find", "find *", "tree", "tree *", "type *",
    "sed *", "awk *",
    "git status*", "git diff*", "git log*", "git show*", "git ls-files*", "git rev-parse*",
    "python --version", "python3 --version", "pytest --collect-only*", "node --version",
]

MUTATION_PATTERNS = [
    "pytest", "pytest *", "python -m pytest*", "python3 -m pytest*",
    "npm test*", "cargo test*", "go test*",
    "ruff check*", "ruff format*", "eslint*", "black *", "prettier*",
    "tee", "tee *", "git config*", "git add*", "git commit*", "git checkout*", "git switch*",
    "git branch*", "git merge*", "git rebase*", "git apply*", "git stash*",
]

NETWORK_PATTERNS = [
    "curl *", "wget *", "pip install*", "pip3 install*", "uv pip install*",
    "python -m pip install*", "python3 -m pip install*",
    "python -m http.server*", "python3 -m http.server*",
    "npm install*", "npm add*", "pnpm add*", "pnpm install*", "yarn add*",
    "cargo add*", "git push*", "git fetch*", "git pull*", "git clone*",
    "ssh *", "scp *", "rsync *", "nc *", "ncat *", "invoke-webrequest*", "iwr *",
]

DESTRUCTIVE_PATTERNS = [
    "rm *", "rm", "del *", "erase *", "rmdir *", "rd *", "remove-item *",
    "git reset*", "git clean*", "git push *--force*", "git push *-f*",
    "git branch *-d*", "drop database*", "drop table*",
    "mkfs*", "dd if=*", "format *", "diskpart*", "shred *", "truncate *",
    "shutdown*", "reboot*", "eval *",
]

PRIVILEGED_PATTERNS = [
    "sudo", "sudo *", "sudoedit*", "su", "su *", "doas *", "runas *",
    "chmod *", "chown *", "chgrp *", "systemctl *", "service *",
    "icacls *", "takeown *", "reg *", "net user*", "net localgroup*",
]

_SHELL_EXECUTABLES = {
    "sh", "bash", "zsh", "dash", "ksh", "fish",
    "pwsh", "powershell", "powershell.exe", "cmd", "cmd.exe",
}
_PIPE_INTERPRETERS = _SHELL_EXECUTABLES | {"python", "python3", "py", "node", "perl", "ruby", "eval"}
_TRANSPARENT_WRAPPERS = {"env", "command", "nohup", "nice", "time", "timeout"}
_SENSITIVE_ENV_VARS = {
    "PATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "PYTHONPATH",
    "NODE_OPTIONS",
    "BASH_ENV",
    "ENV",
    "IFS",
    "PERL5OPT",
    "RUBYOPT",
    "GIT_EXTERNAL_DIFF",
}

_PYTHON_DESTRUCTIVE_RE = re.compile(
    r"\b(?:os\.system|os\.popen|subprocess\.|shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir)\b|\b(?:exec|eval|__import__)\s*\(|\.unlink\s*\(",
    re.IGNORECASE,
)
_PYTHON_NETWORK_RE = re.compile(
    r"\b(?:urllib|requests|httpx|http\.client|socket|aiohttp|ftplib|smtplib)\b",
    re.IGNORECASE,
)
_NODE_DESTRUCTIVE_RE = re.compile(
    r"\b(?:child_process|execSync|spawnSync|fs\.rm|fs\.unlink|fs\.rmdir)\b",
    re.IGNORECASE,
)
_NODE_NETWORK_RE = re.compile(
    r"\b(?:http\.request|https\.request|net\.connect)\b|\bfetch\s*\(",
    re.IGNORECASE,
)
_REDIR_OUT_RE = re.compile(r"(?:^|[\s\"'A-Za-z0-9_.\-/])(?:1>|2>|&>|\d*>|>>|>\|)")


def _higher_risk(a: CommandRisk, b: CommandRisk) -> CommandRisk:
    for r in RISK_PRIORITY:
        if a == r or b == r:
            return r
    return CommandRisk.UNKNOWN


class CommandPolicy:
    """Classifies terminal commands into security risk tiers."""

    @classmethod
    def split_command_with_ops(cls, command: str) -> List[Tuple[str, str]]:
        """Split a compound command into (segment, following_operator) tuples without breaking quotes."""
        results: List[Tuple[str, str]] = []
        current: List[str] = []
        quote: Optional[str] = None
        paren_depth = 0
        index = 0

        while index < len(command):
            char = command[index]
            if quote:
                current.append(char)
                if char == "\\" and quote == '"' and index + 1 < len(command):
                    index += 1
                    current.append(command[index])
                elif char == quote:
                    quote = None
            elif char == "\\":
                current.append(char)
                index += 1
                if index < len(command):
                    current.append(command[index])
            elif char in "\"'":
                quote = char
                current.append(char)
            elif char in "$<>" and index + 1 < len(command) and command[index + 1] == "(":
                paren_depth += 1
                current.append(char + "(")
                index += 1
            elif char == "(" and paren_depth > 0:
                paren_depth += 1
                current.append(char)
            elif char == ")" and paren_depth > 0:
                paren_depth -= 1
                current.append(char)
            elif paren_depth == 0 and char in "&|;\n":
                if char == "&" and (
                    (index > 0 and command[index - 1] == ">")
                    or (index + 1 < len(command) and command[index + 1] == ">")
                ):
                    current.append(char)
                    index += 1
                    continue
                op = char
                if char in "&|" and index + 1 < len(command) and command[index + 1] == char:
                    op = char * 2
                    index += 1
                seg = "".join(current).strip()
                if seg:
                    results.append((seg, op))
                current = []
            else:
                current.append(char)
            index += 1

        tail = "".join(current).strip()
        if tail:
            results.append((tail, ""))
        return results

    @classmethod
    def split_command(cls, command: str) -> List[str]:
        """Split a compound command on pipes, semicolons, newlines, and & without breaking quotes."""
        return [seg for seg, _ in cls.split_command_with_ops(command)]

    @classmethod
    def _extract_substitutions(cls, segment: str) -> Tuple[List[str], bool]:
        """Extract inner commands from $(...), `...`, <(...), >(...) outside single quotes.

        Returns (inner_commands, has_unclosed_or_opaque_sub).
        """
        subs: List[str] = []
        opaque = False
        quote: Optional[str] = None
        i = 0
        n = len(segment)

        while i < n:
            ch = segment[i]
            if quote == "'":
                if ch == "'":
                    quote = None
                i += 1
                continue

            if ch == "'" and quote is None:
                quote = "'"
                i += 1
                continue

            if ch == "\\":
                i += 2
                continue

            if ch == '"':
                quote = None if quote == '"' else '"'
                i += 1
                continue

            if ch == "`":
                end = i + 1
                while end < n:
                    if segment[end] == "\\" and end + 1 < n:
                        end += 2
                        continue
                    if segment[end] == "`":
                        break
                    end += 1
                if end >= n:
                    opaque = True
                    break
                inner = segment[i + 1 : end].strip()
                if inner:
                    subs.append(inner)
                i = end + 1
                continue

            is_cmd_sub = ch == "$" and i + 1 < n and segment[i + 1] == "("
            is_proc_sub = ch in "<>" and i + 1 < n and segment[i + 1] == "("
            if is_cmd_sub or is_proc_sub:
                start = i + 2
                depth = 1
                j = start
                in_q: Optional[str] = None
                while j < n and depth > 0:
                    c = segment[j]
                    if in_q == "'":
                        if c == "'":
                            in_q = None
                    elif c == "\\":
                        j += 1
                    elif c in "\"'":
                        in_q = None if in_q == c else c
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                    j += 1
                if depth != 0:
                    opaque = True
                    break
                inner = segment[start : j - 1].strip()
                if inner:
                    subs.append(inner)
                    if is_proc_sub and ch == ">":
                        proc_tokens = cls._tokenize(inner)
                        proc_core, _ = cls._strip_env_and_wrappers(proc_tokens)
                        if proc_core:
                            proc_exe = PurePosixPath(proc_core[0].replace("\\", "/")).name.lower()
                            if proc_exe in _PIPE_INTERPRETERS:
                                subs.append("eval " + inner)
                i = j
                continue

            i += 1

        return subs, opaque

    @classmethod
    def _has_file_redirection(cls, segment: str) -> bool:
        """Detect output redirections (>, >>, &>, >|) outside quotes, ignoring >&1/>&2 and /dev/null."""
        quote: Optional[str] = None
        i = 0
        n = len(segment)
        while i < n:
            ch = segment[i]
            if quote:
                if ch == "\\" and quote == '"' and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch == "\\":
                i += 2
                continue
            if ch in "\"'":
                quote = ch
                i += 1
                continue
            if ch == ">":
                # Process substitution >(...) is handled separately
                if i + 1 < n and segment[i + 1] == "(":
                    i += 1
                    continue
                # Allow 2>&1 / 1>&2 / >&1 / >&2
                rest = segment[i:].lstrip(">|& ")
                if segment[i : i + 3] in (">&1", ">&2"):
                    i += 3
                    continue
                if re.match(r"^/dev/null(?:\s|[;&|)]|$)", rest):
                    i += 1
                    continue
                return True
            i += 1
        return False

    @staticmethod
    def _tokenize(part: str) -> List[str]:
        try:
            return shlex.split(part, posix=True)
        except ValueError:
            return part.split()

    @classmethod
    def _strip_env_and_wrappers(cls, tokens: List[str]) -> Tuple[List[str], Optional[CommandRisk]]:
        """Strip leading VAR=val assignments and transparent wrappers like env/nice/nohup."""
        min_risk: Optional[CommandRisk] = None
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            low = tok.lower()
            if "=" in tok and not tok.startswith("-") and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
                var_name = tok.split("=", 1)[0].upper()
                if var_name in _SENSITIVE_ENV_VARS:
                    min_risk = _higher_risk(min_risk or CommandRisk.READ_ONLY, CommandRisk.UNKNOWN)
                idx += 1
                continue
            if low in _TRANSPARENT_WRAPPERS:
                idx += 1
                # Skip short/long flags on env/nice/timeout
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    flag = tokens[idx].lower()
                    idx += 1
                    if low == "env" and flag in ("-u", "--unset", "-c", "--chdir") and idx < len(tokens):
                        idx += 1
                if low == "timeout" and idx < len(tokens) and re.match(r"^\d+(?:\.\d+)?[smhd]?$", tokens[idx], re.IGNORECASE):
                    idx += 1
                continue
            break
        return tokens[idx:], min_risk

    @classmethod
    def _classify_python_inline(cls, code: str) -> CommandRisk:
        low = code.lower()
        if "sudo " in low or "chmod(" in low or "chown(" in low:
            return CommandRisk.PRIVILEGED
        if _PYTHON_DESTRUCTIVE_RE.search(code):
            # Inspect os.system("...") / subprocess payload if string literal present
            if "rm -rf" in low or "rmtree" in low or "unlink" in low or "remove" in low or "os.system" in low or "subprocess" in low:
                return CommandRisk.DESTRUCTIVE
            return CommandRisk.MUTATION
        if _PYTHON_NETWORK_RE.search(code):
            return CommandRisk.NETWORK
        return CommandRisk.UNKNOWN

    @classmethod
    def _classify_node_inline(cls, code: str) -> CommandRisk:
        if _NODE_DESTRUCTIVE_RE.search(code):
            return CommandRisk.DESTRUCTIVE
        if _NODE_NETWORK_RE.search(code):
            return CommandRisk.NETWORK
        return CommandRisk.UNKNOWN

    @classmethod
    def _check_read_only_safety(cls, tokens: List[str]) -> Optional[CommandRisk]:
        """Override read-only classification when dangerous flags are used."""
        if not tokens:
            return None
        cmd = PurePosixPath(tokens[0].replace("\\", "/")).name.lower()
        flags = [t.lower() for t in tokens[1:]]

        if cmd == "find":
            if "-delete" in flags:
                return CommandRisk.DESTRUCTIVE
            for idx, f in enumerate(flags):
                if f in ("-exec", "-execdir", "-ok", "-okdir"):
                    inner = " ".join(tokens[1 + idx + 1 :]).rstrip(";+ ")
                    if inner:
                        inner_risk, _ = cls.classify(inner)
                        return _higher_risk(inner_risk, CommandRisk.MUTATION)
                    return CommandRisk.MUTATION
                if f in ("-fprint", "-fprint0", "-fprintf", "-fls"):
                    return CommandRisk.MUTATION

        if cmd == "sed":
            for f in flags:
                if f == "--in-place" or f.startswith("--in-place=") or f == "-i" or (
                    f.startswith("-") and not f.startswith("--") and "i" in f[1:]
                ):
                    return CommandRisk.MUTATION

        if cmd in ("awk", "gawk", "mawk", "nawk"):
            joined = " ".join(tokens[1:])
            if re.search(r"\bsystem\s*\(", joined, re.IGNORECASE):
                return CommandRisk.DESTRUCTIVE
            if "-i" in flags or any(f.startswith("--inplace") for f in flags):
                return CommandRisk.MUTATION
            if re.search(r"(?:>>?|\|\s*getline)", joined, re.IGNORECASE):
                return CommandRisk.MUTATION

        if cmd == "sort":
            for f in flags:
                if f == "-o" or f.startswith("-o") or f == "--output" or f.startswith("--output="):
                    return CommandRisk.MUTATION

        if cmd == "uniq":
            positional = [t for t in tokens[1:] if not t.startswith("-")]
            if len(positional) >= 2:
                return CommandRisk.MUTATION

        if cmd == "rg":
            for f in flags:
                if f == "--pre" or f.startswith("--pre="):
                    return CommandRisk.MUTATION

        if cmd == "tree":
            for f in flags:
                if f == "-o" or f.startswith("-o"):
                    return CommandRisk.MUTATION

        if cmd == "date":
            for f in flags:
                if f == "-s" or f == "--set" or f.startswith("--set="):
                    return CommandRisk.MUTATION

        if cmd == "git" and len(tokens) >= 2:
            sub = tokens[1].lower()
            if sub == "diff" and any(f == "--output" or f.startswith("--output=") for f in flags):
                return CommandRisk.MUTATION
            if sub == "branch" and any(f in ("-d", "-D", "--delete") for f in flags):
                return CommandRisk.DESTRUCTIVE

        return None

    @classmethod
    def classify_single(cls, part: str) -> CommandRisk:
        clean = part.strip()
        if not clean:
            return CommandRisk.READ_ONLY

        overall: Optional[CommandRisk] = None

        # 1. Inspect command/process substitutions ($(...), `...`, <(...), >(...))
        subs, opaque_sub = cls._extract_substitutions(clean)
        if opaque_sub:
            overall = _higher_risk(overall or CommandRisk.READ_ONLY, CommandRisk.UNKNOWN)
        for sub_cmd in subs:
            sub_risk, _ = cls.classify(sub_cmd)
            overall = _higher_risk(overall or CommandRisk.READ_ONLY, sub_risk)
            # Any substitution prevents a command from being treated as purely READ_ONLY
            if overall == CommandRisk.READ_ONLY:
                overall = CommandRisk.UNKNOWN

        # 2. Check shell output redirection (> / >> / &>)
        has_redir = cls._has_file_redirection(clean)
        if has_redir:
            overall = _higher_risk(overall or CommandRisk.READ_ONLY, CommandRisk.MUTATION)

        # 3. Tokenize and unwrap VAR=val / env / nice / nohup
        tokens = cls._tokenize(clean)
        core_tokens, wrapper_min_risk = cls._strip_env_and_wrappers(tokens)
        if wrapper_min_risk is not None:
            overall = _higher_risk(overall or CommandRisk.READ_ONLY, wrapper_min_risk)

        if not core_tokens:
            return overall or CommandRisk.UNKNOWN

        exe_raw = core_tokens[0].lower()
        exe = PurePosixPath(exe_raw.replace("\\", "/")).name
        has_path_prefix = exe_raw != exe
        if has_path_prefix:
            overall = _higher_risk(overall or CommandRisk.READ_ONLY, CommandRisk.UNKNOWN)

        # Dynamic/obfuscated variable expansion as executable (e.g. $CMD or ${FOO})
        if exe_raw.startswith(("$", "%")):
            return _higher_risk(overall or CommandRisk.UNKNOWN, CommandRisk.UNKNOWN)

        # xargs <target>
        if exe == "xargs":
            rest = [t for t in core_tokens[1:] if not t.startswith("-")]
            if rest:
                sub_risk, _ = cls.classify(" ".join(rest))
                return _higher_risk(overall or CommandRisk.MUTATION, _higher_risk(sub_risk, CommandRisk.MUTATION))
            return _higher_risk(overall or CommandRisk.MUTATION, CommandRisk.MUTATION)

        # Shell -c / -lc / -Command / /c / -EncodedCommand wrappers
        if exe in _SHELL_EXECUTABLES:
            is_pwsh = exe in ("pwsh", "powershell", "powershell.exe")
            for idx, tok in enumerate(core_tokens[1:], start=1):
                low_tok = tok.lower()
                if is_pwsh and low_tok in ("-encodedcommand", "-enc", "-en", "-e") and idx + 1 < len(core_tokens):
                    return _higher_risk(overall or CommandRisk.DESTRUCTIVE, CommandRisk.DESTRUCTIVE)
                is_exec_flag = (
                    low_tok in ("-c", "/c", "-command")
                    or (not is_pwsh and low_tok.startswith("-") and not low_tok.startswith("--") and "c" in low_tok[1:])
                )
                if is_exec_flag and idx + 1 < len(core_tokens):
                    inner_cmd = " ".join(core_tokens[idx + 1 :])
                    sub_risk, _ = cls.classify(inner_cmd)
                    return _higher_risk(overall or CommandRisk.UNKNOWN, sub_risk)
            return _higher_risk(overall or CommandRisk.UNKNOWN, CommandRisk.UNKNOWN)

        # python -c "..." / node -e "..."
        if exe in ("python", "python3", "py") and len(core_tokens) >= 3:
            for idx, tok in enumerate(core_tokens[1:], start=1):
                if tok == "-c" and idx + 1 < len(core_tokens):
                    py_risk = cls._classify_python_inline(core_tokens[idx + 1])
                    return _higher_risk(overall or CommandRisk.READ_ONLY, py_risk)
        if exe in ("node", "nodejs") and len(core_tokens) >= 3:
            for idx, tok in enumerate(core_tokens[1:], start=1):
                if tok in ("-e", "--eval") and idx + 1 < len(core_tokens):
                    node_risk = cls._classify_node_inline(core_tokens[idx + 1])
                    return _higher_risk(overall or CommandRisk.READ_ONLY, node_risk)

        # Canonical lowercased string after unwrapping prefixes for pattern matching
        canonical = " ".join([exe] + core_tokens[1:]).lower()
        matched_risk: Optional[CommandRisk] = None

        for pattern in PRIVILEGED_PATTERNS:
            if fnmatch.fnmatch(canonical, pattern):
                matched_risk = CommandRisk.PRIVILEGED
                break
        if matched_risk is None:
            for pattern in DESTRUCTIVE_PATTERNS:
                if fnmatch.fnmatch(canonical, pattern):
                    matched_risk = CommandRisk.DESTRUCTIVE
                    break
        if matched_risk is None:
            for pattern in NETWORK_PATTERNS:
                if fnmatch.fnmatch(canonical, pattern):
                    matched_risk = CommandRisk.NETWORK
                    break
        if matched_risk is None:
            flag_override = cls._check_read_only_safety(core_tokens)
            if flag_override is not None:
                matched_risk = flag_override
        if matched_risk is None:
            for pattern in READ_ONLY_PATTERNS:
                if fnmatch.fnmatch(canonical, pattern):
                    matched_risk = CommandRisk.READ_ONLY
                    break
        if matched_risk is None:
            for pattern in MUTATION_PATTERNS:
                if fnmatch.fnmatch(canonical, pattern):
                    matched_risk = CommandRisk.MUTATION
                    break
        if matched_risk is None:
            matched_risk = CommandRisk.UNKNOWN

        return _higher_risk(overall, matched_risk) if overall is not None else matched_risk

    @classmethod
    def classify(cls, command: str) -> Tuple[CommandRisk, List[str]]:
        """Classify a compound command; the highest risk wins."""
        seg_ops = cls.split_command_with_ops(command)
        if not seg_ops:
            return CommandRisk.READ_ONLY, []

        parts = [seg for seg, _ in seg_ops]
        risks: List[CommandRisk] = []

        for idx, (seg, op) in enumerate(seg_ops):
            risks.append(cls.classify_single(seg))
            # Check pipe into shell/interpreter (single `|`, not `||`)
            if op == "|" and idx + 1 < len(seg_ops):
                next_tokens = cls._tokenize(seg_ops[idx + 1][0])
                next_core, _ = cls._strip_env_and_wrappers(next_tokens)
                if next_core:
                    next_exe = PurePosixPath(next_core[0].replace("\\", "/")).name.lower()
                    if next_exe in _PIPE_INTERPRETERS:
                        risks.append(CommandRisk.DESTRUCTIVE)

        for priority in RISK_PRIORITY:
            if priority in risks:
                return priority, parts

        return CommandRisk.UNKNOWN, parts
