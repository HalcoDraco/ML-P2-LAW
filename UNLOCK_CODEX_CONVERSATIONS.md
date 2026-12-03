# Unlock Codex conversations

Run these commands in a VS Code terminal on the remote sciCORE host. If you can still reach the old window, close it normally first.

1. List the processes holding conversation locks. The first column is the PID.

   ```bash
   lslocks --noheadings --notruncate --output PID,COMMAND,TYPE,MODE,PATH \
     | rg -F -- "$HOME/.codex/thread-writer-locks/"
   ```

2. Replace `12345` with the candidate PID. Check its start time and command to confirm it is the `codex app-server` from the disconnected window.

   ```bash
   stale_pid=12345
   ps -p "$stale_pid" -o pid,ppid,lstart,args
   ```

3. Stop the confirmed stale process. Run step 1 again to verify its locks are gone, then reopen the affected conversations.

   ```bash
   kill -TERM "$stale_pid"
   ```

Leave the `.lock` files in place. Linux releases the locks when the process exits.
