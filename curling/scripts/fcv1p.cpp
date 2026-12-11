// Parameterised copy of DigitalCurling's FCV1 simulator (simulator_fcv1.cpp, MIT,
// UEC Takeshi Ito Laboratory): same friction, curl and Box2D collision code, plus four knobs
//   prm[0] fric  multiplies the longitudinal deceleration (ice speed)
//   prm[1] curl  multiplies the curl (yaw) rate
//   prm[2] rest  stone-stone restitution (FCV1: 1.0)
//   prm[3] mu    stone-stone friction (FCV1: 0.2)
// and removal of stones that leave play (touch a side line or fully cross the back line).
// (1, 1, 1, 0.2) with removal off reproduces FCV1. Metres; hack at the origin, +y toward the
// far house, tee at (0, 38.405); angular velocity ccw positive.
#include <box2d/box2d.h>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr float kRadius = 0.145f;
constexpr float kMass = 19.96f;
constexpr float kG = 9.80665f;
constexpr float kDt = 0.001f;
constexpr float kEps = std::numeric_limits<float>::epsilon();

struct Contacts : b2ContactListener {
    long n = 0;
    int first = -1;           // first stone touched by stone 0
    b2Vec2 at = b2Vec2_zero;  // stone 0's centre at that contact
    void PostSolve(b2Contact* c, const b2ContactImpulse*) override {
        ++n;
        b2Body* A = c->GetFixtureA()->GetBody();
        b2Body* B = c->GetFixtureB()->GetBody();
        auto a = static_cast<int>(A->GetUserData().pointer);
        auto b = static_cast<int>(B->GetUserData().pointer);
        if (first < 0 && (a == 0 || b == 0)) {
            first = a == 0 ? b : a;
            at = (a == 0 ? A : B)->GetPosition();
        }
    }
};
}  // namespace

extern "C" {

// n stones at xy[2n] (stone 0 is thrown with shot = {v0, angle from +x, angular velocity});
// bounds = {half_width, back_y}, a value <= 0 disables that removal.
// out[2n] = final positions, NaN for removed stones. If path != nullptr, every `every` steps the
// positions of all n stones are appended to path (at most cap samples, count in *len).
// Returns the number of contact steps; *first (if not null) = first stone touched by stone 0, or -1, and
// first_xy (if not null) = stone 0's centre at that contact.
long fcv1p_sim(int n, const double* xy, const double* shot, const double* prm, const double* bounds,
               double* out, int every, int cap, double* path, int* len, int* first, double* first_xy)
{
    b2World world(b2Vec2(0.f, 0.f));
    Contacts contacts;
    world.SetContactListener(&contacts);

    b2BodyDef bd;
    bd.type = b2_dynamicBody;
    bd.bullet = true;
    b2CircleShape shape;
    shape.m_radius = kRadius;
    b2FixtureDef fd;
    fd.shape = &shape;
    fd.friction = static_cast<float>(prm[3]);
    fd.restitution = static_cast<float>(prm[2]);
    fd.restitutionThreshold = 0.f;
    fd.density = kMass / (b2_pi * kRadius * kRadius);

    std::vector<b2Body*> body(n);
    for (int i = 0; i < n; ++i) {
        bd.position.Set(static_cast<float>(xy[2 * i]), static_cast<float>(xy[2 * i + 1]));
        bd.userData.pointer = static_cast<uintptr_t>(i);
        body[i] = world.CreateBody(&bd);
        body[i]->CreateFixture(&fd);
    }
    float const v0 = static_cast<float>(shot[0]), angle = static_cast<float>(shot[1]);  // float math as in FCV1
    body[0]->SetLinearVelocity(b2Vec2(v0 * std::cos(angle), v0 * std::sin(angle)));
    body[0]->SetAngularVelocity(static_cast<float>(shot[2]));

    float const fric = static_cast<float>(prm[0]), curl = static_cast<float>(prm[1]);
    float const half_width = static_cast<float>(bounds[0]), back_y = static_cast<float>(bounds[1]);
    if (len) *len = 0;

    for (int step = 0; step < 300000; ++step) {
        bool stopped = true;
        for (b2Body* b : body) {
            if (!b->IsEnabled()) continue;
            if (b->GetLinearVelocity().LengthSquared() > kEps || b->GetAngularVelocity() > kEps) {
                stopped = false;
                break;
            }
        }
        if (path && every > 0 && step % every == 0 && *len < cap) {
            for (int i = 0; i < n; ++i) {
                b2Vec2 p = body[i]->GetPosition();
                bool on = body[i]->IsEnabled();
                path[(*len * n + i) * 2] = on ? p.x : NAN;
                path[(*len * n + i) * 2 + 1] = on ? p.y : NAN;
            }
            ++*len;
        }
        if (stopped) break;

        for (b2Body* b : body) {
            if (!b->IsEnabled()) continue;
            b2Vec2 e = b->GetLinearVelocity();
            float const speed = e.Normalize();
            float const w = b->GetAngularVelocity();
            if (speed > kEps) {
                float const acc = -fric * (0.00200985f / (speed + 0.06385782f) + 0.00626286f) * kG;
                float const ns = speed + acc * kDt;
                if (ns <= 0.f) {
                    b->SetLinearVelocity(b2Vec2_zero);
                } else {
                    float const yaw_rate = std::abs(w) <= kEps ? 0.f
                        : (w > 0.f ? 1.0f : -1.0f) * curl * 0.00820f * std::pow(speed, -0.8f);
                    float const yaw = yaw_rate * kDt;
                    b->SetLinearVelocity(ns * std::cos(yaw) * e + ns * std::sin(yaw) * e.Skew());
                }
            }
            if (std::abs(w) > kEps) {
                float const da = -0.025f / std::max(speed, 0.001f) * kDt;
                b->SetAngularVelocity(std::abs(w) <= std::abs(da) ? 0.f : w + da * w / std::abs(w));
            }
        }
        world.Step(kDt, 8, 3);
        for (b2Body* b : body) {
            if (!b->IsEnabled()) continue;
            b2Vec2 p = b->GetPosition();
            if ((half_width > 0.f && std::abs(p.x) + kRadius >= half_width) ||
                (back_y > 0.f && p.y - kRadius >= back_y))
                b->SetEnabled(false);
        }
    }
    for (int i = 0; i < n; ++i) {
        b2Vec2 p = body[i]->GetPosition();
        bool on = body[i]->IsEnabled();
        out[2 * i] = on ? p.x : NAN;
        out[2 * i + 1] = on ? p.y : NAN;
    }
    if (first) *first = contacts.first;
    if (first_xy) { first_xy[0] = contacts.at.x; first_xy[1] = contacts.at.y; }
    return contacts.n;
}

}  // extern "C"
