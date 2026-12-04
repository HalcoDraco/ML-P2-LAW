# Unlock Codex conversations

Run these commands in a VS Code terminal connected to the same sciCORE host as the affected conversations. If you can still reach the old window, close it normally first.

1. List the processes holding conversation locks. The first column is the PID, and the lock filename identifies the conversation.

   ```bash
   lslocks --noheadings --notruncate --output PID,COMMAND,TYPE,MODE,PATH |
     grep -F -- "${CODEX_HOME:-$HOME/.codex}/thread-writer-locks/"
   ```

   If the command prints no rows or errors, try reopening the conversations. If Codex still reports a lock, check that you're on the right host and using the same `CODEX_HOME` as the extension.

2. Replace `12345` with the candidate PID. Check the owner, start time and command to confirm it is your `codex app-server` from the disconnected window. A single process can hold locks for several conversations.

   ```bash
   stale_pid=12345
   ps -ww -p "$stale_pid" -o user:20,pid,ppid,lstart,args
   ```

3. Stop the confirmed stale process.

   ```bash
   kill -TERM "$stale_pid"
   ```

   Run step 1 again. Once the rows for that PID are gone, reopen the affected conversations. Active windows may still appear in the list.

Leave the `.lock` files in place. Linux releases the locks when the process exits.

## Combined command

Enter `y` for each PID you verify belongs to a stale `codex app-server` from a disconnected window.

```bash
(
  set -o pipefail
  locks=$(
    lslocks --noheadings --notruncate --output PID,COMMAND,TYPE,MODE,PATH |
      grep -F -- "${CODEX_HOME:-$HOME/.codex}/thread-writer-locks/"
  ) || exit
  printf '%s\n' "$locks"

  while IFS= read -r stale_pid; do
    ps -ww -p "$stale_pid" -o user:20,pid,ppid,lstart,args || continue
    read -r -p "Stop PID $stale_pid? [y/N] " confirm </dev/tty || break
    if [[ $confirm == [yY] ]]; then
      kill -TERM "$stale_pid"
    fi
  done < <(awk '$1 ~ /^[1-9][0-9]*$/ && !seen[$1]++ { print $1 }' <<< "$locks")
)
```
