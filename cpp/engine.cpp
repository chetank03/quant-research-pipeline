#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

py::dict simulate_fills(
    const std::vector<double>& signal,
    const std::vector<double>& prices,
    const std::vector<double>& volumes,
    const std::vector<double>& slice_weights,
    const std::vector<double>& curve_shares,
    double fee_bps,
    double participation_rate,
    double initial_position = 0.0,
    double initial_price = std::numeric_limits<double>::quiet_NaN()
) {
    size_t n = signal.size();
    if (prices.size() != n || volumes.size() != n) {
        throw std::invalid_argument("signal, prices, and volumes must be the same length");
    }

    if (n == 0) {
        py::dict result;
        result["position"] = std::vector<double>{};
        result["pnl"] = std::vector<double>{};
        result["cost"] = std::vector<double>{};
        return result;
    }

    std::vector<double> weights = slice_weights.empty()
        ? std::vector<double>{1.0}
        : slice_weights;
    std::vector<double> shares = curve_shares.empty() ? weights : curve_shares;
    if (shares.size() != weights.size()) {
        throw std::invalid_argument("curve_shares must be empty or the same length as slice_weights");
    }

    double weight_sum = 0.0;
    for (double w : weights) weight_sum += w;
    if (std::abs(weight_sum - 1.0) > 1e-9) {
        throw std::invalid_argument("slice_weights must sum to 1.0");
    }
    double share_sum = 0.0;
    for (double s : shares) share_sum += s;
    if (std::abs(share_sum - 1.0) > 1e-9) {
        throw std::invalid_argument("curve_shares must sum to 1.0");
    }

    std::vector<double> position(n, 0.0);
    std::vector<double> pnl(n, 0.0);
    std::vector<double> cost(n, 0.0);

    double prev_position = initial_position;
    double prev_price = std::isnan(initial_price) ? prices[0] : initial_price;

    for (size_t i = 0; i < n; ++i) {
        double trade = signal[i] - prev_position;
        double total_cost = 0.0;

        for (size_t s = 0; s < weights.size(); ++s) {
            double slice_trade = trade * weights[s];
            double slice_volume = volumes[i] * shares[s];
            double participation = slice_volume > 0.0
                ? std::abs(slice_trade) / slice_volume
                : 0.0;
            double slippage_bps = participation_rate * participation * 10000.0;
            double sign = slice_trade >= 0.0 ? 1.0 : -1.0;
            double fill_price = prices[i] * (1.0 + sign * (fee_bps + slippage_bps) / 10000.0);
            total_cost += std::abs(slice_trade) * sign * (fill_price - prices[i]);
        }

        double price_change = prices[i] - prev_price;
        position[i] = signal[i];
        cost[i] = total_cost;
        pnl[i] = prev_position * price_change - cost[i];

        prev_position = position[i];
        prev_price = prices[i];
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
        py::arg("slice_weights"), py::arg("curve_shares"),
        py::arg("fee_bps"), py::arg("participation_rate"),
        py::arg("initial_position") = 0.0,
        py::arg("initial_price") = std::numeric_limits<double>::quiet_NaN()
    );
}
