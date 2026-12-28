// Load test of the prediction API, for k6. API sets the base URL, RATE the calls per second at the top:
// docker run --rm -i --network host grafana/k6:2.4.0 run -e RATE=50 - < load/predictions.js
import http from "k6/http";
import { check } from "k6";

const API = __ENV.API || "http://api.localhost";
const RATE = Number(__ENV.RATE || 50);

// config/universe.yaml with its changes of 2026-05-13 and 2026-08-03
const SYMBOLS = [
  "ACB", "BID", "BSR", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG", "LPB",
  "MBB", "MCH", "MSN", "MWG", "SAB", "SHB", "SSB", "SSI", "STB", "TCB",
  "TCX", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VPL", "VRE",
];

export const options = {
  scenarios: {
    predictions: {
      executor: "ramping-arrival-rate",
      startRate: 5,
      timeUnit: "1s",
      preAllocatedVUs: 50,
      maxVUs: 200,
      stages: [
        { target: RATE, duration: "30s" },
        { target: RATE, duration: "60s" },
        { target: 0, duration: "10s" },
      ],
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.001"],
    http_req_duration: ["p(95)<250"],
    checks: ["rate>0.999"],
    dropped_iterations: ["count<1"],
  },
};

function parsed(response) {
  try {
    return response.json();
  } catch (_error) {
    return null;
  }
}

export default function () {
  const symbol = SYMBOLS[Math.floor(Math.random() * SYMBOLS.length)];
  const response = http.get(`${API}/predictions/${symbol}`, {
    tags: { name: "GET /predictions/<symbol>" },
  });
  const body = parsed(response);
  check(response, {
    "status is 200": (r) => r.status === 200,
    "answers the symbol asked for": () => body !== null && body.symbol === symbol,
    "prediction is finite": () => body !== null && Number.isFinite(body.prediction),
  });
}
