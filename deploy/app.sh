#!/usr/bin/env bash
# Set up, start and stop the app on AWS. Run it in AWS CloudShell; docs/deploy.md has the steps.
set -euo pipefail

NAME=order-app
PORT=8501
HERE=$(cd "$(dirname "$0")" && pwd)
export AWS_PAGER=""

usage() {
  cat <<END
bash app.sh setup EMAIL    create everything on AWS, or update it
bash app.sh key            save the Anthropic API key
bash app.sh start ADDRESS  start the app for one internet address, from checkip.amazonaws.com
bash app.sh status         show whether it is running
bash app.sh stop           stop it
bash app.sh logs           show the last messages of the app
bash app.sh delete         remove everything, including the uploaded data
END
}

fail() {
  echo "$*" >&2
  exit 1
}

output() {
  local value
  value=$(aws cloudformation describe-stacks --stack-name "$NAME" --output text \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" 2>/dev/null) || value=""
  [[ -n "$value" && "$value" != None ]] ||
    fail "Nothing is set up in this region yet. Run: bash app.sh setup EMAIL"
  echo "$value"
}

# Tasks that are running or still starting.
tasks() {
  local found
  found=$(aws ecs list-tasks --cluster "$NAME" --family "$NAME" --desired-status RUNNING \
    --query "taskArns[]" --output text)
  [[ "$found" == None ]] || echo "$found"
}

field() {
  aws ecs describe-tasks --cluster "$NAME" --tasks "$1" --query "tasks[0].$2" --output text
}

address_of() {
  local card
  card=$(field "$1" "attachments[0].details[?name=='networkInterfaceId'].value | [0]")
  [[ "$card" == eni-* ]] || return 0
  aws ec2 describe-network-interfaces --network-interface-ids "$card" \
    --query "NetworkInterfaces[0].Association.PublicIp" --output text
}

setup() {
  [[ "${1:-}" == *@*.* ]] || fail "Add the email address for cost warnings: bash app.sh setup EMAIL"
  aws cloudformation deploy --stack-name "$NAME" --template-file "$HERE/template.yaml" \
    --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --parameter-overrides "Email=$1"
  local region
  region=$(aws configure get region || true)
  echo
  echo "Add these two variables in GitHub, under Settings > Secrets and variables > Actions > Variables:"
  echo "  AWS_ROLE_ARN  $(output PublishRoleArn)"
  echo "  AWS_REGION    ${AWS_REGION:-${AWS_DEFAULT_REGION:-$region}}"
  echo
  echo "Upload clean.parquet, forecasts.parquet and past_forecasts.parquet here:"
  echo "  https://console.aws.amazon.com/s3/upload/$(output Bucket)"
}

save_key() {
  local key
  read -rsp "Key: " key
  echo
  [[ "$key" =~ ^sk-ant-[A-Za-z0-9_-]+$ ]] || fail "That isn't an Anthropic key, which starts with sk-ant-."
  # Through a file that only this user can read, so that the key isn't part of a command.
  request=$(mktemp)
  trap 'rm -f "$request"' EXIT
  printf '{"Name": "/%s/anthropic-key", "Type": "SecureString", "Overwrite": true, "Value": "%s"}' \
    "$NAME" "$key" >"$request"
  aws ssm put-parameter --cli-input-json "file://$request" >/dev/null
  echo "Saved. The app reads it when it starts."
}

allow_only() {
  local group=$1 old
  old=$(aws ec2 describe-security-groups --group-ids "$group" --output text \
    --query "SecurityGroups[0].IpPermissions[].IpRanges[].CidrIp")
  for range in $old; do
    aws ec2 revoke-security-group-ingress --group-id "$group" --protocol tcp --port "$PORT" \
      --cidr "$range" >/dev/null
  done
  aws ec2 authorize-security-group-ingress --group-id "$group" --protocol tcp --port "$PORT" \
    --cidr "$2/32" >/dev/null
}

start() {
  [[ "${1:-}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] ||
    fail "Open https://checkip.amazonaws.com in your browser, then run: bash app.sh start ADDRESS"
  local bucket group task subnets state health
  bucket=$(output Bucket)
  group=$(output FirewallId)
  for file in clean.parquet forecasts.parquet; do
    aws s3api head-object --bucket "$bucket" --key "$file" >/dev/null 2>&1 ||
      fail "$file is missing. Upload it at https://console.aws.amazon.com/s3/upload/$bucket"
  done
  aws ecr describe-images --repository-name "$NAME" --image-ids imageTag=latest >/dev/null 2>&1 ||
    fail "There is no image yet. Run the Publish image workflow in GitHub first."

  allow_only "$group" "$1"
  task=$(tasks)
  task=${task%%[[:space:]]*}
  if [[ -z "$task" ]]; then
    subnets=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true \
      --query "Subnets[].SubnetId" --output text | tr -s '[:space:]' ',')
    subnets=${subnets%,}
    [[ -n "$subnets" ]] || fail "This region has no default network. Run: aws ec2 create-default-vpc"
    task=$(aws ecs run-task --cluster "$NAME" --task-definition "$NAME" --launch-type FARGATE \
      --network-configuration "awsvpcConfiguration={subnets=[$subnets],securityGroups=[$group],assignPublicIp=ENABLED}" \
      --query "tasks[0].taskArn" --output text)
    [[ -n "$task" && "$task" != None ]] || fail "AWS didn't start the app. Try again in a few minutes."
  fi

  echo "Starting, usually one to two minutes..."
  for _ in $(seq 60); do
    state=$(field "$task" lastStatus)
    health=$(field "$task" healthStatus)
    if [[ "$state" == STOPPED ]]; then
      echo "The app stopped: $(field "$task" stoppedReason)" >&2
      fail "For its last messages, run: bash app.sh logs"
    fi
    if [[ "$state" == RUNNING && "$health" == HEALTHY ]]; then
      echo "Open http://$(address_of "$task"):$PORT"
      echo "It stops by itself 3 hours after it started. To stop it sooner: bash app.sh stop"
      return
    fi
    sleep "${WAIT:-5}"
  done
  fail "It isn't ready after 5 minutes. Look at bash app.sh logs, or stop it with bash app.sh stop"
}

status() {
  local running task state
  output Bucket >/dev/null
  running=$(tasks)
  if [[ -z "$running" ]]; then
    echo "Not running, so it costs nothing but storage."
    return
  fi
  for task in $running; do
    state=$(field "$task" lastStatus)
    if [[ "$state" == RUNNING ]]; then
      echo "Running since $(field "$task" startedAt): http://$(address_of "$task"):$PORT"
    else
      echo "Not open yet, its state is $state."
    fi
  done
}

stop() {
  local running task
  output Bucket >/dev/null
  running=$(tasks)
  if [[ -z "$running" ]]; then
    echo "It wasn't running."
    return
  fi
  for task in $running; do
    aws ecs stop-task --cluster "$NAME" --task "$task" >/dev/null
  done
  echo "Stopped."
}

delete() {
  local bucket sure
  bucket=$(output Bucket)
  read -rp "This removes the app, its data on AWS and the saved key. Type delete to go on: " sure
  [[ "$sure" == delete ]] || fail "Nothing was removed."
  stop
  aws s3 rm "s3://$bucket" --recursive
  aws ssm delete-parameter --name "/$NAME/anthropic-key" 2>/dev/null || true
  aws cloudformation delete-stack --stack-name "$NAME"
  aws cloudformation wait stack-delete-complete --stack-name "$NAME"
  echo "Everything is removed."
}

case "${1:-}" in
  setup) setup "${2:-}" ;;
  key) save_key ;;
  start) start "${2:-}" ;;
  status) status ;;
  stop) stop ;;
  logs) aws logs tail "/$NAME" --since 1d ;;
  delete) delete ;;
  *) usage ;;
esac
