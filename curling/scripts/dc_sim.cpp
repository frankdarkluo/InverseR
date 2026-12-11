// Line-protocol driver for the DigitalCurling FCV1 simulator (coordinates in metres,
// origin at the hack, centre line x = 0, tee at y = 38.405; angular velocity ccw positive).
//   calc tx ty w                 -> v0 angle w        FCV1 CalculateShot to stop at (tx, ty)
//   sim w v0 angle k x1 y1 ...   -> contacts x0 y0 x1 y1 ...
//     stone 0 is thrown from the origin with speed v0 at angle (radians from +x);
//     stones 1..k sit still at the given positions; contacts = contact steps seen.
//   path ...  (same arguments as sim) -> the sim line, then a line of stone-0 positions every 50 ms
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include "simulator_fcv1.hpp"
#include "simulator_fcv1_factory.hpp"

namespace dc = digitalcurling;
namespace dcs = digitalcurling::simulators;

int main() {
    dcs::SimulatorFCV1Factory factory;
    auto sim = factory.CreateSimulator();
    auto const& fcv1 = static_cast<dcs::SimulatorFCV1 const&>(*sim);
    std::cout.precision(8);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string mode;
        in >> mode;
        if (mode == "calc") {
            float tx, ty, w;
            in >> tx >> ty >> w;
            try {
                auto s = fcv1.CalculateShot(dc::Vector2(tx, ty), 0.f, w);
                std::cout << s.translational_velocity << ' ' << s.release_angle << ' ' << s.angular_velocity << '\n';
            } catch (std::exception const&) {
                std::cout << "nan nan nan\n";
            }
        } else if (mode == "sim" || mode == "path") {
            float w, v0, ang;
            int k;
            in >> w >> v0 >> ang >> k;
            dcs::ISimulator::AllStones stones;
            stones[0].emplace(dc::Vector2(), 0.f, dc::Vector2(v0 * std::cos(ang), v0 * std::sin(ang)), w);
            for (int i = 1; i <= k; ++i) {
                float x, y;
                in >> x >> y;
                stones[i].emplace(dc::Vector2(x, y), 0.f, dc::Vector2(), 0.f);
            }
            sim->SetStones(stones);
            long contacts = 0;
            std::ostringstream path;
            path.precision(6);
            for (int step = 0; step < 300000 && !sim->AreAllStonesStopped(); ++step) {
                if (step % 50 == 0) path << sim->GetStones()[0]->position.x << ' ' << sim->GetStones()[0]->position.y << ' ';
                sim->Step();
                contacts += static_cast<long>(sim->GetCollisions().size());
            }
            auto const& out = sim->GetStones();
            std::cout << contacts;
            for (int i = 0; i <= k; ++i) std::cout << ' ' << out[i]->position.x << ' ' << out[i]->position.y;
            std::cout << '\n';
            if (mode == "path") std::cout << path.str() << '\n';
        } else {
            std::cout << "error\n";
        }
        std::cout.flush();
    }
}
