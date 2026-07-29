#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <vector>

namespace py = pybind11;

py::dict simulate_fills(
    const std::vector<double>& signal,
    const std::vector<double>& prices,
    const std::vector<double>& volumes,
    const std::vector<double>& slice_weights,
    double fee_bps,
    double participation_rate,
    double initial_position = 0.0
) {
    size_t n = signal.size();
    std::vector<double> weights = slice_weights.empty()
        ? std::vector<double>{1.0}
        : slice_weights;

    std::vector<double> position(n, 0.0);
    std::vector<double> pnl(n, 0.0);
    std::vector<double> cost(n, 0.0);

    double prev_position = initial_position;
    for (size_t i = 0; i < n; ++i) {
        double trade = signal[i] - prev_position;
        double total_cost = 0.0;

        for (double w : weights) {
            double slice_trade = trade * w;
            double participation = volumes[i] > 0.0
                ? std::abs(slice_trade) / volumes[i]
                : 0.0;
            double slippage_bps = participation_rate * participation * 10000.0;
            double sign = slice_trade >= 0.0 ? 1.0 : -1.0;
            double fill_price = prices[i] * (1.0 + sign * (fee_bps + slippage_bps) / 10000.0);
            total_cost += std::abs(slice_trade) * sign * (fill_price - prices[i]);
        }

        position[i] = signal[i];
        cost[i] = total_cost;
        double price_change = (i > 0) ? (prices[i] - prices[i - 1]) : 0.0;
        pnl[i] = prev_position * price_change - cost[i];

        prev_position = position[i];
    }

    py::dict result;
    result["position"] = position;
    result["pnl"] = pnl;
    result["cost"] = cost;
    return result;
}

PYBIND11_MODULE(alpha_engine, m) {
    m.def(
        "simulate_fills", &simulate_fills,
        py::arg("signal"), py::arg("prices"), py::arg("volumes"),
        py::arg("slice_weights"), py::arg("fee_bps"), py::arg("participation_rate"),
        py::arg("initial_position") = 0.0
    );
}
