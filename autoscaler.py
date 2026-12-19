# Pretend autoscaler: asks the API and adds servers. Needs app.py running.
import httpx

API = "http://localhost:8000"


def autoscaler_check(rps, servers):
    answer = httpx.post(f"{API}/predict", json={"requests_per_second": rps}).json()
    if answer["scale_up"]:
        servers += 1
        print(f"Traffic {rps}: model says CPU {answer['predicted_cpu']}%. Adding a server, now {servers}.")
    else:
        print(f"Traffic {rps}: model says CPU {answer['predicted_cpu']}%. No change, {servers} servers.")
    return servers


if __name__ == "__main__":
    servers = 3
    for rps in [400, 500, 600, 650]:
        servers = autoscaler_check(rps, servers)
