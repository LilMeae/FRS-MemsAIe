# Troubleshooting

Start with `.\frs-ai check` and `.\frs-ai status`.

| Problem | What to do |
|---|---|
| `setup.ps1` "cannot be loaded because running scripts is disabled" | Use the full command from the README, with `-ExecutionPolicy Bypass` |
| "Not set up yet" | Run `setup.ps1`. If you used `-Venv`, set `FRS_VENV` to the same path |
| `WinError 206` or a DLL fails to load | The Python environment's path is too long. Run `setup.ps1 -Venv C:\frs-env` |
| Chrome not found | Set `FRS_CHROME` to the full path of `chrome.exe` |
| No matches are played for minutes | A new model is learning from the recordings, up to about 10 minutes at a time. The training window shows how far it is |
| "Training is already running" | Use `.\frs-ai stop` and wait for it to finish. If it crashed, the lock frees itself |
| "frsim.com served its automated-access block page" | The site refused the bots. Contact its developers; do not try to get around it |
| "menu never appeared" | Check your connection and whether the site opens in the bot's window |
| `Timeout` errors now and then | One window missed one match; training carries on. If they repeat, the site's menus have probably changed: see [Development](development.md) |
| `hz` below about 6 | The computer is overloaded. Use fewer `--windows`, close other programs, plug the laptop in |
| "window N is not using the GPU" | Update the graphics driver and plug the laptop in. In Windows Settings > System > Display > Graphics, set Chrome to High performance |
| Computer gets hot | Use `--windows 2` or `3` and keep the vents clear |
| Models fail to load with a size mismatch | They come from an older version with different inputs. Move them out of `runs/` and train again |

**Can I move or resize the windows?** Yes, including tiling them. Do not minimise them, and do not click or type inside the game.

**Can I use the computer meanwhile?** Yes. Keep it awake: training stops while it sleeps.

**The game updated and everything broke.** Training relies on the site's menus and internal state. `hook.js` and `browser.py` are the parts to repair.
