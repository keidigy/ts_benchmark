"""Submit one benchmark task or inspect a submitted task with AWS CLI v2."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def aws_json(*args: str) -> dict:
    result = subprocess.run(["aws", *args, "--output", "json"], check=True,
                            capture_output=True, text=True)
    return json.loads(result.stdout)


def submit(config: dict) -> str:
    network = {"awsvpcConfiguration": {
        "subnets": config["subnet_ids"],
        "securityGroups": config["security_group_ids"],
        "assignPublicIp": "DISABLED",
    }}
    request = {
        "cluster": config["cluster"], "taskDefinition": config["task_definition"],
        "launchType": "FARGATE", "count": 1, "networkConfiguration": network,
        "overrides": {"containerOverrides": [{"name": "compute", "environment": [{
            "name": "TSB_STORAGE_CONFIG_S3_URI", "value": config["storage_config_s3_uri"]}]}]},
    }
    with tempfile.TemporaryDirectory(prefix="tsb-ecs-") as directory:
        path = Path(directory) / "request.json"
        path.write_text(json.dumps(request))
        result = aws_json("ecs", "run-task", "--region", config["region"],
                          "--cli-input-json", f"file://{path}")
    if result.get("failures") or len(result.get("tasks", [])) != 1:
        raise RuntimeError(f"ECS 작업 제출 실패: {result.get('failures')}")
    return result["tasks"][0]["taskArn"]


def status(config: dict, task_arn: str) -> dict:
    result = aws_json("ecs", "describe-tasks", "--region", config["region"],
                      "--cluster", config["cluster"], "--tasks", task_arn)
    if result.get("failures") or len(result.get("tasks", [])) != 1:
        raise RuntimeError(f"ECS 작업 조회 실패: {result.get('failures')}")
    task = result["tasks"][0]
    return {"taskArn": task_arn, "status": task.get("lastStatus"),
            "stoppedReason": task.get("stoppedReason"),
            "containers": [{"name": item.get("name"), "exitCode": item.get("exitCode"),
                            "reason": item.get("reason")} for item in task.get("containers", [])]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="run.sample.json을 채운 파일")
    parser.add_argument("--task-arn", help="지정하면 새 작업 대신 상태를 조회")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text("utf-8"))
    result = status(config, args.task_arn) if args.task_arn else {"taskArn": submit(config)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
