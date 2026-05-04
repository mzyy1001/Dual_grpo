# SSH keys for resume-on-other-PC

Copy these to `~/.ssh/` on the new PC and `chmod 600 id_server_chen` after copy.

## Chen server (8x A100-80GB)
- Host: `122.225.39.134`, Port: `2222`, User: `chenhongrui`
- Key: `id_server_chen`
- Connect: `ssh -i ~/.ssh/id_server_chen -p 2222 chenhongrui@122.225.39.134`

See `../reference_chen_server.md` for details (paths, conda env, etc.).
