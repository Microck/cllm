# Open WebUI

Start `cllm serve` and connect [Open WebUI](https://docs.openwebui.com/) to the OpenAI API at `http://127.0.0.1:8080/v1`. Choose model `cllm`.

If you run Open WebUI inside Docker, the container's loopback address belongs to the container. Use the [Compose example](../webui/docker-compose.yml), replace the API key placeholder with your generated `gateway_api_key` and set `relay_host` to an address the container can reach. Restart the gateway after changing its address. Keep the Compose file containing the key private.

Start the container with `docker compose up -d` from the `webui` directory. The example uses `http://host.docker.internal:8080/v1` for its API connection. Open `http://localhost:3000` in your browser. The example disables WebUI authentication, so restrict its published port to loopback.
