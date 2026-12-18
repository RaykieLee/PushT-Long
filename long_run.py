from engine import *
import pymunk, cv2, json, sys


def observe(env, posts):
    im = env.render()
    for x, y, r in posts:
        cv2.circle(
            im,
            (round(x * 224 / 512), round(y * 224 / 512)),
            round(r * 224 / 512),
            (236, 127, 49),
            -1,
            cv2.LINE_AA,
        )
    return im


def task(model, case, posts, limit=60):
    goals = case["goals"]
    env = create_scene(case["start"])
    trace = [env._get_obs().tolist()]
    actions = []
    passed = []
    decisions = []
    blocked = []
    for x, y, r in posts:
        post = pymunk.Circle(env.space.static_body, r, (x, y))
        post.friction = 1
        post.filter = pymunk.ShapeFilter(categories=2, mask=1)
        for shape in env.agent.shapes:
            shape.filter = pymunk.ShapeFilter(categories=4)
        for shape in env.block.shapes:
            shape.filter = pymunk.ShapeFilter(categories=1)
        env.space.add(post)
    step = env.space.step

    def tick(dt):
        # The original pusher is kinematic. Prevent it crossing a post or wall.
        p = env.agent.position
        v = env.agent.velocity
        q = p + dt * v
        for x, y, r in posts:
            delta = q - (x, y)
            if delta.length < r + 15:
                q = pymunk.Vec2d(x, y) + delta.normalized() * (r + 15)
                blocked.append(len(trace))
        q = pymunk.Vec2d(*(min(488, max(23, k)) for k in q))
        if (q - p - dt * v).length > 1e-8:
            env.agent.velocity = (q - p) / dt
        step(dt)
        trace.append(env._get_obs().tolist())

    env.space.step = tick
    for goal in goals:
        target = np.array(goal)
        ref = create_scene(goal)
        img = observe(ref, posts)
        ref.close()
        env._goal = img
        env._set_goal_state(target)
        n = len(actions)
        while len(actions) - n < limit:
            h = ([[0, 0]] * 5 + actions)[-5:]
            plan = decide(model, [observe(env, posts)], [img], [h])[0]
            decisions.append(len(actions))
            for a in plan[:5]:
                obs, _, ok, _, _ = env.step(a)
                actions.append(a.tolist())
                if ok:
                    break
            if ok:
                break
        if not ok:
            break
        passed.append(len(actions))
    env.space.step = step
    env.close()
    return dict(
        case=case,
        posts=posts,
        passed=passed,
        trace=trace,
        actions=actions,
        decisions=decisions,
        blocked=blocked,
        limit=limit,
    )


if __name__ == "__main__":
    model = load_model()
    for f in sys.argv[1:]:
        c = json.loads(Path(f).read_text())
        r = task(model, c["case"], c["posts"], c.get("limit", 60))
        print(f, r["passed"], len(r["actions"]), len(r["blocked"]), flush=True)
        Path(f + ".out").write_text(json.dumps(r))
