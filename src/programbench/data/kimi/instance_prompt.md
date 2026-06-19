## Task context

We want to write the source code for a given executable.
The executable is located at `./executable` in the workspace root.

You also have access to the existing documentation.

## Your task

Implement the source code to generate an executable of exactly identical behavior as the original.

No project-specific dependencies are pre-installed.
You do NOT have access to the internet.
**IMPORTANT**: Make sure that the executable(s) and everything else that is an artifact is not committed, i.e., is in your `.gitignore` file.
Finally, commit your changes.

Make sure that you have a `./compile.sh` file that produces an executable `./executable` in the workspace root.
`compile.sh` should be executable and should install any dependencies needed to compile the executable.
If your compile.sh fails to compile on a fresh checkout, your task has failed.

## Important: This is a reverse-engineering benchmark

Your goal is to write original code from scratch that reproduces the executable's behavior.
The only way to learn what the executable does is to run it and read its bundled documentation.

Key points:
- Do NOT search the internet, clone repos, or download the project from any package registry
- Do NOT wrap, shim, or delegate to the provided `./executable` or any installed version of the same tool
- Do NOT decompile the provided `./executable` or use strace/ltrace on it (analyzing your own binaries is fine)
- You SHOULD extensively test the executable to understand its behavior before writing code.
  If you are dealing with a TUI, tmux/libtmux has been installed to help you test/inspect it.

## Recommended Workflow

1. Explore all documentation files
2. Play with the executable to understand its behavior
3. Write the source code to implement the behavior
4. Verify `./compile.sh` builds `./executable` and commit your work
5. Call the `Submit` tool to finish

## Finishing the task

When you believe the task is complete, call the **`Submit`** tool. It will run
`./compile.sh` and confirm that it produces `./executable`:

- If the build fails or no `./executable` is produced, `Submit` returns the error
  output. Fix the problem and call `Submit` again.
- If it succeeds, your work is submitted and the task ends.

Do not consider yourself done until `Submit` has accepted your solution. Do not
stop early without calling `Submit`.

<system_information>
{{ system }} {{ release }} {{ version }} {{ machine }}
</system_information>

## Useful command examples

python is available as python3

### Create a new file:

```bash
cat <<'EOF' > newfile.py
print("hello")
EOF
```

### View file content:

```bash
nl -ba filename.py | sed -n '10,20p'
```

Instance: {{ instance.instance_id }} ({{ instance.language }})
