# Running the survey every night (Fedora, systemd user timer)

One-time setup, in a terminal. The commands assume `pipeline.py`, `night_run.py`, `tess-night.service`
and `tess-night.timer` are saved in `~/Programming/tess` next to the other scripts.

```bash
cd ~/Programming/tess
mkdir -p survey

# install the timer
mkdir -p ~/.config/systemd/user
cp tess-night.service tess-night.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now tess-night.timer

# let it run even when you're logged out
loginctl enable-linger $USER

# check it's scheduled (NEXT should be 22:00)
systemctl --user list-timers tess-night.timer
```

Keep the computer from sleeping overnight. In GNOME, go to Settings > Power and set
"Automatic Suspend" to Off (at least "When Plugged In"). The screen can still blank and lock;
that doesn't stop the run.

Test it before the first night:

```bash
~/tess-env/bin/python ~/Programming/tess/night_run.py --dry-run   # lists the next fields
systemctl --user start tess-night.service                          # starts a run now
tail -f ~/Programming/tess/survey/night.log                        # watch it (Ctrl+C to stop watching)
systemctl --user stop tess-night.service                           # stop the test run
```

In the morning, read `survey/NIGHT_<date>.txt`. Every star that has passed so far is in
`survey/all_passed.csv`, and each field's details are in `survey/f_ra..._dec.../REPORT.txt`.

To pause the nightly runs: `systemctl --user disable --now tess-night.timer`
