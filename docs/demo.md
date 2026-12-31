# Public demo

A copy of the app that anyone can open, for example from a link on a resume. It runs on
[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud), which is
free. The app on AWS isn't affected.

**The data is made up.** `demo/make_data.py` invents the sales, the real pipeline forecasts them, and
the result is in `demo/data`. A test makes the sales again and compares them, so other data
can't end up there unnoticed. The demo never reads `data/`.

## Limits on the chat

| | |
| --- | --- |
| Messages in one visit | 10. Reloading the page starts a new visit |
| Messages a day, all visitors together | 100. The count starts over at midnight UTC, and when the app restarts or wakes up |
| Length of a message | 300 characters |
| Money | The monthly spend limit you set below |

The first three are in `demo/limits.py` and keep one visitor from using up the budget. Only the spend
limit holds in every case, so don't skip it. Going by the largest reply allowed, 100 messages cost less than $1.

## Set it up

**1. Make a key with its own spend limit.** In the Claude Console:

1. Create a workspace named `demo` at https://platform.claude.com/settings/workspaces.
2. Open https://platform.claude.com/spending/spend-limits. Under **Workspace limits**, choose `demo` and
   set a **Monthly spend limit**, for example $5.
3. Create a key at https://platform.claude.com/settings/keys, and choose the `demo` workspace for it.
   Don't reuse the key of the AWS app, because the limit only covers this workspace.

**2. Deploy.** At https://share.streamlit.io, sign in with GitHub and allow access to private repositories. Then:

1. Click **Create app**, and say that you already have an app.
2. Fill in the repository `carlosjzamoras/Forecastplusoptimization`, the branch `main` and the file
   `demo/streamlit_app.py`. Under **App URL**, choose the address.
3. Under **Advanced settings**, keep Python 3.12 and paste this in **Secrets**, with your key:

   ```
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```

4. Save and deploy. The first start installs the packages, which takes a few minutes.

**3. Make it public.** An app from a private repository starts out private. Click **Share** in the app
and turn on **Make this app public**. This doesn't change the repository, which stays private. Open the link in a private
browser window to check that it works without signing in.

## Good to know

- After 12 hours without visitors the app goes to sleep. Anyone can wake it with one click, but has
  to wait a little, so open it yourself before an interview.
- Streamlit lists it as "public and searchable", so people can also find it without your link.
- A merge into `main` updates the demo by itself.
- To turn off the chat, remove the key under **Settings > Secrets** in Streamlit. The rest keeps working.
- To make new data, run `python -m demo.make_data`. It takes about a minute.
