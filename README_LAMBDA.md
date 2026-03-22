# AWS Lambda — Ingest + Query

This document covers two Lambda functions:

| Function | File | Trigger | Purpose |
|---|---|---|---|
| `standup-agent-ingest` | `lambda_ingest.py` | S3 `ObjectCreated` | Ingest a transcript JSON into Aurora |
| `standup-agent-query` | `lambda_query.py` | API Gateway / Function URL | Query the vector DB and return a Claude-generated answer |

The local CLI (`python cli.py ingest` / `python cli.py query`) is **unchanged** and continues to work independently.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  INGEST                                             │
│                                                     │
│  S3 Bucket                                          │
│  └── standup-agent/transcripts/*.json               │
│          │  ObjectCreated event                     │
│          ▼                                          │
│  Lambda (lambda_ingest.handler)                     │
│          │  Download → Parse → Chunk → Embed        │
│          ▼                                          │
│  Aurora PostgreSQL (standup-agent schema)           │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  QUERY                                              │
│                                                     │
│  Client (HTTP POST)                                 │
│          │  { "question": "..." }                   │
│          ▼                                          │
│  API Gateway / Function URL                         │
│          ▼                                          │
│  Lambda (lambda_query.handler)                      │
│          │  Route → Retrieve → Rerank → Claude      │
│          ▼                                          │
│  { "answer": "...", "intent": "..." }               │
└─────────────────────────────────────────────────────┘
```

**Key constraint:** Both Lambdas must be in the **same VPC** as your Aurora cluster, since Aurora is not publicly accessible.

---

## Prerequisites

- AWS CLI configured (`aws configure`)
- Docker installed (for building the container image)
- Aurora PostgreSQL cluster with pgvector + pg_trgm extensions enabled and `schema.sql` already applied
- An S3 bucket for transcripts
- ECR repository for the Lambda image

---

## Step 1 — Create an ECR Repository

```bash
aws ecr create-repository \
  --repository-name standup-agent-ingest \
  --region us-east-1
```

Note the `repositoryUri` from the output — you'll use it throughout.

---

## Step 2 — Build and Push the Docker Image

```bash
# Authenticate Docker to ECR
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin \
    <account_id>.dkr.ecr.us-east-1.amazonaws.com

# Build
docker build -f Dockerfile.lambda -t standup-agent-ingest .

# Tag
docker tag standup-agent-ingest \
  <account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest

# Push
docker push \
  <account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest
```

---

## Step 3 — Create the IAM Execution Role

Create `lambda-trust-policy.json`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "lambda.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
```

```bash
# Create role
aws iam create-role \
  --role-name standup-agent-lambda-role \
  --assume-role-policy-document file://lambda-trust-policy.json

# Attach AWS-managed policies
aws iam attach-role-policy \
  --role-name standup-agent-lambda-role \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole

aws iam attach-role-policy \
  --role-name standup-agent-lambda-role \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
```

### S3 read permission

Create `s3-read-policy.json` (replace `YOUR_BUCKET`):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::YOUR_BUCKET/standup-agent/transcripts/*"
    }
  ]
}
```

```bash
aws iam put-role-policy \
  --role-name standup-agent-lambda-role \
  --policy-name S3TranscriptRead \
  --policy-document file://s3-read-policy.json
```

### Bedrock permission (if using Bedrock embeddings instead of OpenAI)

```bash
aws iam attach-role-policy \
  --role-name standup-agent-lambda-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonBedrockFullAccess
```

---

## Step 4 — VPC and Security Group Setup

Lambda must reach Aurora on port 5432.

```bash
# Create a security group for Lambda
aws ec2 create-security-group \
  --group-name standup-agent-lambda-sg \
  --description "Lambda ingest function" \
  --vpc-id <your_vpc_id>
```

Then in the AWS Console (or CLI), add an **inbound rule** to your **Aurora security group**:
- Type: PostgreSQL (port 5432)
- Source: the Lambda security group ID created above

Note the following IDs — you will need them in Step 5:
- Lambda subnet IDs (private subnets in the same VPC as Aurora)
- Lambda security group ID

---

## Step 5 — Create the Lambda Function

```bash
aws lambda create-function \
  --function-name standup-agent-ingest \
  --package-type Image \
  --code ImageUri=<account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest \
  --role arn:aws:iam::<account_id>:role/standup-agent-lambda-role \
  --timeout 300 \
  --memory-size 1024 \
  --vpc-config SubnetIds=<subnet-id-1>,<subnet-id-2>,SecurityGroupIds=<lambda-sg-id> \
  --environment "Variables={
    DATABASE_URL=postgresql://<user>:<password>@<aurora-endpoint>:5432/<dbname>,
    ANTHROPIC_API_KEY=sk-ant-...,
    OPENAI_API_KEY=sk-...
  }"
```

> **Bedrock instead of OpenAI:** omit `OPENAI_API_KEY` (or leave it as `...`). Lambda's IAM role grants Bedrock access automatically via `boto3`.

### Configuration notes

| Setting | Recommended value | Reason |
|---|---|---|
| Timeout | 300s (5 min) | Embedding a large transcript takes time |
| Memory | 1024 MB | Holds embedding arrays in memory |
| VPC | Same VPC as Aurora | Aurora is not publicly reachable |

---

## Step 6 — Configure S3 Event Notification

```bash
# Allow S3 to invoke Lambda
aws lambda add-permission \
  --function-name standup-agent-ingest \
  --statement-id s3-trigger \
  --action lambda:InvokeFunction \
  --principal s3.amazonaws.com \
  --source-arn arn:aws:s3:::YOUR_BUCKET

# Add event notification (save as notification.json first)
```

Create `notification.json`:

```json
{
  "LambdaFunctionConfigurations": [
    {
      "LambdaFunctionArn": "arn:aws:lambda:us-east-1:<account_id>:function:standup-agent-ingest",
      "Events": ["s3:ObjectCreated:*"],
      "Filter": {
        "Key": {
          "FilterRules": [
            { "Name": "prefix", "Value": "standup-agent/transcripts/" },
            { "Name": "suffix", "Value": ".json" }
          ]
        }
      }
    }
  ]
}
```

```bash
aws s3api put-bucket-notification-configuration \
  --bucket YOUR_BUCKET \
  --notification-configuration file://notification.json
```

---

## Step 7 — Test the Trigger

Upload a transcript to S3:

```bash
aws s3 cp transcripts/meeting_sprint_retro_march13.json \
  s3://YOUR_BUCKET/standup-agent/transcripts/meeting_sprint_retro_march13.json
```

Check logs in CloudWatch:

```bash
aws logs tail /aws/lambda/standup-agent-ingest --follow
```

Expected log output:
```
INFO Downloading s3://YOUR_BUCKET/standup-agent/transcripts/meeting_sprint_retro_march13.json
INFO Parsed transcript: meeting_id=82001234567
INFO   24 speaker turns
INFO   36 chunks (24 speaker_turn, 12 rolling_window)
INFO   Upserted 36 chunks for meeting 82001234567
INFO Ingestion complete: standup-agent/transcripts/meeting_sprint_retro_march13.json
```

---

## Updating the Ingest Lambda (re-deploy)

```bash
# Rebuild and push
docker build -f Dockerfile.lambda -t standup-agent-ingest .
docker tag standup-agent-ingest \
  <account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest
docker push \
  <account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest

# Update Lambda to use the new image
aws lambda update-function-code \
  --function-name standup-agent-ingest \
  --image-uri <account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest
```

---

## Query Lambda — `lambda_query.py`

The query Lambda exposes the full RAG pipeline (route → vector search → rerank → Claude) over HTTP.

### Request / Response

**POST** to the Function URL or API Gateway endpoint:

```json
{
    "question": "What tasks were assigned in the March 10 call?",
    "verbose": false
}
```

Response:

```json
{
    "question": "What tasks were assigned in the March 10 call?",
    "answer": "The following tasks were assigned...",
    "intent": "task_lookup"
}
```

`intent` will be one of: `speaker_time`, `task_lookup`, `topic_search`, `summary`.

### Deploy the Query Lambda

The query Lambda uses the **same Docker image** — only the handler entry point differs.

```bash
# Create the function (same image, different CMD)
aws lambda create-function \
  --function-name standup-agent-query \
  --package-type Image \
  --code ImageUri=<account_id>.dkr.ecr.us-east-1.amazonaws.com/standup-agent-ingest:latest \
  --role arn:aws:iam::<account_id>:role/standup-agent-lambda-role \
  --timeout 60 \
  --memory-size 1024 \
  --vpc-config SubnetIds=<subnet-id-1>,<subnet-id-2>,SecurityGroupIds=<lambda-sg-id> \
  --environment "Variables={
    DATABASE_URL=postgresql://<user>:<password>@<aurora-endpoint>:5432/<dbname>,
    ANTHROPIC_API_KEY=sk-ant-...,
    OPENAI_API_KEY=sk-...
  }" \
  --image-config Command=["lambda_query.handler"]
```

### Enable a Function URL (simplest way to call it over HTTP)

```bash
aws lambda create-function-url-config \
  --function-name standup-agent-query \
  --auth-type AWS_IAM

# Allow your IAM user/role to invoke it
aws lambda add-permission \
  --function-name standup-agent-query \
  --statement-id allow-invoke \
  --action lambda:InvokeFunctionUrl \
  --principal arn:aws:iam::<account_id>:root \
  --function-url-auth-type AWS_IAM
```

The Function URL is returned in the `create-function-url-config` output. Call it with:

```bash
curl -X POST https://<function-url-id>.lambda-url.us-east-1.on.aws/ \
  -H "Content-Type: application/json" \
  --aws-sigv4 "aws:amz:us-east-1:lambda" \
  --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
  -d '{"question": "What tasks were assigned in the March 10 call?"}'
```

Or invoke directly via CLI (no HTTP needed):

```bash
aws lambda invoke \
  --function-name standup-agent-query \
  --payload '{"question": "Summarize the sprint retro"}' \
  --cli-binary-format raw-in-base64-out \
  response.json && cat response.json
```

### Configuration notes

| Setting | Recommended value | Reason |
|---|---|---|
| Timeout | 60s | Claude + embedding calls; 30s is usually sufficient |
| Memory | 1024 MB | Embedding arrays + Claude response buffering |

---

## Environment Variables Reference

Both Lambdas use the same variables:

| Variable | Required | Description |
|---|---|---|
| `DATABASE_URL` | Yes | Aurora PostgreSQL connection string |
| `ANTHROPIC_API_KEY` | Yes | Required by both ingest (config) and query (Claude calls) |
| `OPENAI_API_KEY` | No | Set to use OpenAI embeddings; omit to fall back to Bedrock |
| `AWS_REGION` | No | Defaults to `us-east-1`; set if your Bedrock/Aurora region differs |
| `BEDROCK_EMBEDDING_MODEL` | No | Defaults to `amazon.titan-embed-text-v2:0` |

---

## Local CLI vs Lambda

| | Local CLI | Lambda |
|---|---|---|
| Ingest | `python cli.py ingest transcripts/` | Upload JSON to `s3://BUCKET/standup-agent/transcripts/` |
| Query | `python cli.py query "..."` | HTTP POST `{"question": "..."}` to Function URL |
| Trigger | Manual | Ingest: automatic on S3 upload · Query: on demand via HTTP |
| Auth | `.env` file | Lambda environment variables + IAM role |
| DB connection | Direct (any network) | Via VPC private subnet |
