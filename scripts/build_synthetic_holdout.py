"""Write the transparent, hand-authored synthetic retrieval stress set.

These alerts were written separately from the original 24 examples. They are
synthetic scenarios, not observations from a production incident stream.
"""

from pathlib import Path

import yaml


ALERTS = {
    "api-error-rate-spike": [
        "Checkout API returned HTTP 500 on 18 percent of requests in the last ten minutes.",
        "Customers report server-side failures from the public endpoint while traffic volume stays normal.",
        "After the release, successful request count fell and 5xx responses rose across several routes.",
    ],
    "api-latency-spike": [
        "The search endpoint p99 response time climbed from 250 ms to 4 seconds without new errors.",
        "Users say pages eventually load but API calls have become much slower at the tail.",
        "Request duration SLO is breached on the gateway although the success rate remains stable.",
    ],
    "compute-crashloop": [
        "A service container starts briefly, exits, and Kubernetes restarts it every few minutes.",
        "The pod never remains healthy long enough to serve traffic; restart counter keeps increasing.",
        "Readiness flickers after startup and the application process repeatedly terminates.",
    ],
    "compute-high-cpu": [
        "The recommendation pod has held CPU above 95 percent for twelve minutes.",
        "Several containers are being CPU-throttled and request processing has slowed.",
        "One worker node shows sustained processor saturation while memory and disk are normal.",
    ],
    "compute-node-not-ready": [
        "One cluster machine stopped sending kubelet heartbeats and its Ready condition changed to false.",
        "Workloads are being evicted from a host that Kubernetes cannot reach.",
        "A node disappeared from available capacity and multiple unrelated pods moved away from it.",
    ],
    "compute-oom-killed": [
        "The API container terminated with exit code 137 after its memory footprint grew sharply.",
        "Kubernetes reports that the process was killed for exceeding its memory limit.",
        "Resident memory climbs on each request burst until the kernel terminates the worker.",
    ],
    "compute-pending-pods": [
        "New replicas remain Pending because the scheduler cannot find a suitable node.",
        "Scaling the deployment created pods, but none have been placed on a machine.",
        "Scheduler events say zero nodes fit the workload's placement and resource requirements.",
    ],
    "compute-resource-quota-exceeded": [
        "Deployment scale-up was rejected because the namespace has reached its CPU quota.",
        "No new pod object appears; the controller reports that resource quota forbids creation.",
        "The team's namespace hit its pod-count ceiling during a traffic-driven scaling event.",
    ],
    "data-db-connection-pool": [
        "Requests wait for a free SQL connection and eventually time out under load.",
        "Every connection in the application pool is checked out; new queries cannot start.",
        "Database health is green, but the service reports pool acquisition failures and 503s.",
    ],
    "data-db-replication-lag": [
        "Users cannot see recently saved records when reads are routed to a secondary database.",
        "The read replica is several minutes behind the primary write position.",
        "WAL replay on the follower has slowed and read-after-write checks are failing.",
    ],
    "data-elt-pipeline-failure": [
        "Today's scheduled warehouse transform did not complete, leaving reporting tables stale.",
        "Business dashboards still show yesterday's numbers after the overnight batch window.",
        "A recurring data job finished with an error and downstream feature tables were not refreshed.",
    ],
    "data-kafka-consumer-lag": [
        "The order-events consumer group is falling further behind the topic's latest offset.",
        "Incoming messages arrive faster than workers process them and the backlog keeps growing.",
        "Streaming data freshness slipped by twenty minutes while producer traffic stayed steady.",
    ],
    "deployment-image-pull-error": [
        "New pods cannot download the container artifact because the registry returns 401.",
        "A rollout is blocked before startup with ErrImagePull events on every new replica.",
        "The image tag exists but nodes cannot authenticate to the private registry.",
    ],
    "deployment-stuck-rollout": [
        "The deployment has not progressed for half an hour; old replicas remain active.",
        "A new revision was applied but available replica count never reaches the target.",
        "Kubernetes reports progress deadline exceeded during the service rollout.",
    ],
    "inference-gpu-oom": [
        "Model inference fails with CUDA out of memory after request context length increases.",
        "GPU VRAM is exhausted during generation while the serving process remains up.",
        "Large batches trigger device-memory allocation failures on the model worker.",
    ],
    "inference-model-load-failure": [
        "The serving pod starts but never finishes loading model weights into memory.",
        "A new model version fails initialization before the inference endpoint becomes ready.",
        "Startup probe expires while the engine is still preparing the model checkpoint.",
    ],
    "inference-request-queue-depth": [
        "Pending inference requests keep accumulating and time to first token is rising.",
        "The model server accepts traffic faster than GPU slots become available.",
        "Request backlog does not drain even though workers continue producing tokens.",
    ],
    "inference-throughput-drop": [
        "Completed tokens per second fell by half although incoming request rate is unchanged.",
        "The serving fleet is handling fewer requests per second without a traffic reduction.",
        "GPU batching efficiency degraded and output token production is below its normal baseline.",
    ],
    "inference-worker-crash": [
        "The vLLM engine process exited unexpectedly and in-flight generations failed.",
        "Inference workers die shortly after accepting requests, forcing a long model reload.",
        "A serving process segfault took a model replica out of service during active traffic.",
    ],
    "network-certificate-expiry": [
        "TLS handshakes fail because the endpoint certificate has passed its validity date.",
        "The internal HTTPS certificate expires in four days and automated rotation is failing.",
        "Clients reject the API with an x509 expired-certificate error after midnight.",
    ],
    "network-dns-failure": [
        "Pods cannot resolve the internal service hostname even though target pods are healthy.",
        "CoreDNS queries are timing out across namespaces and dependencies appear unreachable.",
        "Name lookups for cluster-local services return NXDOMAIN unexpectedly.",
    ],
    "network-ingress-502": [
        "External clients receive 502 Bad Gateway responses from the ingress controller.",
        "The edge proxy has no healthy upstream for the public route and returns 503.",
        "Gateway requests reach the cluster but fail before a backend response is delivered.",
    ],
    "network-service-mesh-error": [
        "Envoy sidecars are rejecting calls after a service-mesh policy update.",
        "The mesh circuit breaker stays open while application pods report healthy.",
        "Istio proxy errors began immediately after a sidecar configuration rollout.",
    ],
    "network-timeout": [
        "Connections to a downstream service hang until the client deadline expires.",
        "Intermittent TCP timeouts affect one dependency while DNS resolution succeeds.",
        "Requests stall between services with no immediate connection-refused response.",
    ],
    "storage-disk-pressure": [
        "Kubelet reports DiskPressure on a worker and begins evicting pods.",
        "A node has almost no free inodes and will not accept new workloads.",
        "Container logs filled the host filesystem, triggering node-level storage pressure.",
    ],
    "storage-etcd-disk": [
        "Control-plane API writes are slow while etcd fsync latency spikes.",
        "The etcd leader is unstable after its data volume ran low on free space.",
        "Cluster changes cannot be committed because control-plane storage I/O is stalled.",
    ],
    "storage-log-volume-full": [
        "One application's log mount is full but the underlying worker node is healthy.",
        "The container cannot append to its log file and reports no space left on device.",
        "A single pod's writable layer filled with verbose logs while other pods continue normally.",
    ],
    "storage-pvc-mount-failure": [
        "A database pod remains ContainerCreating because its bound claim cannot be mounted.",
        "The CSI driver reports Multi-Attach when a stateful workload moves to another node.",
        "Storage attach retries prevent a pod from starting even though its PVC is Bound.",
    ],
}


NO_MATCH_ALERTS = [
    "A customer requests a refund for a duplicate subscription charge.",
    "A user cannot reset a forgotten password in the account portal.",
    "The mobile application layout is clipped on a small phone screen.",
    "A support mailbox is receiving too many marketing messages.",
    "A payroll export contains an incorrect employee tax code.",
    "An invoice PDF has the wrong postal address for one customer.",
    "A browser extension displays the wrong icon in its toolbar.",
    "A product manager needs a new dashboard color palette approved.",
    "One user's profile photo is rotated after uploading from a phone.",
    "A legal document was signed by the wrong approver in the contract system.",
    "A customer wants to change the language of notification emails.",
    "A scheduled meeting invitation shows the wrong time zone.",
    "A spreadsheet formula rounds currency totals incorrectly.",
    "A content editor cannot publish a draft blog post because of permissions.",
    "A warehouse shipment label prints with an outdated return address.",
    "A sales report has an unexpected category name in a chart legend.",
]


def build_cases() -> list[dict]:
    root = Path(__file__).resolve().parents[1]
    available = {p.stem for p in (root / "data" / "runbooks").glob("*.md")}
    if set(ALERTS) != available or any(len(alerts) != 3 for alerts in ALERTS.values()):
        raise ValueError("Each runbook must have exactly three labeled scenarios")
    cases = []
    for runbook, alerts in ALERTS.items():
        for variant, description in enumerate(alerts):
            cases.append({
                "id": f"sh_{len(cases)+1:03d}",
                "alert_description": description,
                "primary_runbook": f"{runbook}.md",
                "expected_runbooks": [f"{runbook}.md"],
                "difficulty": ("easy", "medium", "hard")[variant],
                "category": ("direct", "paraphrase", "confusable")[variant],
            })
    for description in NO_MATCH_ALERTS:
        cases.append({
            "id": f"sh_{len(cases)+1:03d}",
            "alert_description": description,
            "primary_runbook": None,
            "expected_runbooks": [],
            "difficulty": "hard",
            "category": "no_match",
        })
    return cases


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "synthetic-holdout.yaml"
    output.write_text(
        "# Hand-authored synthetic stress set; not production incident data.\n"
        + yaml.safe_dump({"test_cases": build_cases()}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Wrote {len(build_cases())} cases to {output}")
