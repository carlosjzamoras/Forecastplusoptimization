# Run the app on AWS

[Back to the README](../README.md)

The app runs in a container on AWS Fargate, only while you use it. You start it with one command, and
it stops by itself after 3 hours. Everything happens in the browser, so your Mac needs no Docker or
AWS tools.

## What it costs

| | |
| --- | --- |
| Running (half a processor, 1 GB, a public address) | about $0.03 an hour |
| Image and data while it is stopped | about $0.02 a month |
| 20 hours a month | about $0.60 |
| Left on all month, which the 3-hour limit prevents | about $22 |

These are the prices for US East (N. Virginia) in December 2026, before tax. The chat is billed separately,
by Anthropic.

There are four limits on what can go wrong:

- **The app stops itself after 3 hours.** This works without you and without any alert.
- **The Free plan can't charge you.** New AWS customers can choose it when they sign up, and get $100 in credits
  and up to $100 more. It ends after 6 months, or when the credits run out. The account then closes unless you upgrade,
  so keep nothing there that you don't have elsewhere.
- **AWS emails you at $2.50 and at $5 in a month.** This is only a warning, and can come some hours late.
- **On a paid plan, some new accounts can set a spend limit** of $20 a month or more, which pauses everything
  when it is reached. AWS is still rolling it out:
  [Create a spend limit](https://docs.aws.amazon.com/accounts/latest/reference/create-spend-limit.html).

Set a monthly limit for the chat too, at https://platform.claude.com/settings/limits.

## Set it up once

1. **Create an AWS account** at https://aws.amazon.com/free, and choose the Free plan if it is offered. Then
   turn on [MFA](https://console.aws.amazon.com/iam/home#/security_credentials) for your sign-in.
2. **Open [CloudShell](https://console.aws.amazon.com/cloudshell/home)**, a terminal in the browser. Check that the
   region at the top right is the one you want to keep using, such as N. Virginia. Choose
   Actions > Upload file twice, for `deploy/app.sh` and `deploy/template.yaml` from this repo.
3. **Create everything**, with your own email address for the cost warnings. It takes a few minutes and
   ends with two values and a link:

   ```
   bash app.sh setup you@example.com
   ```

4. **Connect GitHub.** Add the two values as variables (not secrets) in the repo, under
   Settings > Secrets and variables > Actions > Variables. Then open Actions > Publish image and choose Run workflow. It
   builds the app and stores it on AWS. From then on this happens after every merge that changes the app.
5. **Upload the data.** Open the link from step 3 and add `clean.parquet`, `forecasts.parquet` and
   `past_forecasts.parquet` from your `data/` folder. The bucket is private.
6. **Save the API key**, if you want the chat. Run this line on its own, then paste the key:

   ```
   bash app.sh key
   ```

## Use it

Open https://checkip.amazonaws.com in the browser where you want to use the app. It shows your internet
address. Then, in CloudShell, start the app for that address:

```
bash app.sh start 203.0.113.7
```

After one or two minutes it prints a link that starts with `http://`. The first page takes about half a minute. When you are done:

```
bash app.sh stop
```

- `bash app.sh status` shows whether it is running, and `bash app.sh logs` its last messages.
- If the page stops loading, your address may have changed. Run `start` again with the new one, which doesn't
  restart the app.
- For a faster app at about $0.05 an hour, run
  `aws cloudformation deploy --stack-name order-app --template-file template.yaml --capabilities CAPABILITY_IAM --parameter-overrides Cpu=1024 Memory=2048`.
- `bash app.sh delete` removes everything, including the data on AWS.

## Update it

A running app keeps the version it started with. To get a change into it:

1. Merge the pull request. If it changes the app, Actions > Publish image runs by itself. Wait for its green check mark.
2. In CloudShell, run `bash app.sh stop`, then `bash app.sh start` with your address. The link is a new one each time.

The data and the key stay on AWS. After a new forecast, upload the three files again as in step 5 of the setup.
A new key is saved with `bash app.sh key`. Both are used from the next start. Only if a change touches `deploy/app.sh` or
`deploy/template.yaml`, upload those two to CloudShell again and run `bash app.sh setup` with your email address.

## Why it is built this way

- **Started by hand, not always on.** A demo is used for a few hours a month. An always-on container costs about 35 times
  as much as 20 hours, and the usual load balancer in front of it about $16 a month more.
- **Fargate and not Lambda or App Runner.** Streamlit keeps a WebSocket open to the browser, which App Runner doesn't
  support and Lambda isn't made for. [Streamlit Community Cloud](https://streamlit.io/cloud) is free, but would leave out AWS and
  still need a private place for the M5 data.
- **One address can connect.** The AWS firewall lets in only the address you name, because anyone who can
  open the app can spend money on the API key. The link is `http`, so the connection isn't encrypted: your network could read
  the orders and what you type in the chat. The API key is never sent to the browser. Encryption would need a domain name
  and more parts to pay for.
- **The key is in Parameter Store**, encrypted. That is free, while Secrets Manager costs $0.40 a month
  for each secret, and mainly adds automatic renewal of keys.
- **GitHub builds the image.** Docker Desktop doesn't support macOS 11. GitHub signs in to AWS with a
  short-lived token that only works from this repo's main branch, so no AWS key is stored.
- **Training isn't in the image.** The app only reads the forecasts, so LightGBM and MLflow stay out, and
  the image is under 200 MB to download.
