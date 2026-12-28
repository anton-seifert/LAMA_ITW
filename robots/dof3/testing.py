from pathlib import Path
from shared.models import model_paths
import numpy as np
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.env_util import make_vec_env

from inputimeout import inputimeout, TimeoutOccurred
from stable_baselines3 import PPO, SAC, TD3, DDPG
import os
import sys
from typing import Optional

from robots.dof2.env import RobotWorldEnv as DOF2_env
from robots.dof3.env import RobotWorldEnv as DOF3_env

ALGO_MAP = {
   "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG
}

ENV_MAP = {
    "test_robot.xml" : DOF2_env,
    "test_robot_3DOF.xml" : DOF3_env
}






def test(start_configs: np.array, general_config: dict, timestamp: Optional[str] = None, anchor : Optional[bool] = False,
         trained_model_path: Optional[str] = None, replay_failures: bool = True):
    #reading from gereral_cofig
    env = Path(general_config["robot_model_path"]).name
    algo = general_config.get("algo")

    if timestamp is None:
        timestamp = general_config.get("timestamp")

    trained_model_path, stats_path = model_paths(general_config, timestamp, trained_model_path)

    #deciding render mode wether its rewatch of failed episodes
    if anchor == True:
        render_mode = "human"
    else:
        render_mode = None

    Env_Class = ENV_MAP[env]
    Algo_Class = ALGO_MAP[algo]
    

    #Map Env
    #env erstelen

    #vecenv erstellen
    env = make_vec_env(
    Env_Class, 
    n_envs=1, 
    env_kwargs={"config": general_config, "render_mode": render_mode,
                **({"target_angle": general_config["target_angle_check"]} if Env_Class is DOF3_env else {})} # no render
    )

    #normalize_vec_env  
    if os.path.exists(stats_path):
        print(f"Lade Normalisierungs-Stats von {stats_path}...")
        env = VecNormalize.load(stats_path, env)
        env.training = False     # Keine Updates der Statistik mehr (frieren)
        env.norm_reward = False  # Wir wollen echte Rewards sehen, keine skalierten
    else:
        print("WARNUNG: Keine VecNormalize Stats gefunden! Roboter könnte zucken.")

    #normalisieren

    #load model
    model = Algo_Class.load(trained_model_path, env = env, device="cpu")


    #test different start config
    rewards = []
    successes = []
    distances = []
    duration = []
    steps = []

    for i, config in enumerate(start_configs):
        print(f"i: {i} config: {config}")
        final_info = None

        env.env_method("set_reset_options", config)
        obs = env.reset()


        done = False
        total_reward = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            
            obs, reward, done, info = env.step(action)

            if isinstance(done, np.ndarray):
                done = done[0]
                info = info[0]
                reward = reward[0]
            
            
            total_reward += reward
        
        final_info = info
        print(f"{final_info.get("stayed_in_target")}  steps: {final_info.get("steps_passed")}  steps_in_goal_space: {final_info.get("total_steps_passed_in_goal_range")}")
        # Daten sammeln
        rewards.append(total_reward)
        # ".get()" mit Default-Wert verhindert Crashs, falls Key fehlt
        successes.append(final_info.get("stayed_in_target"))
        distances.append(final_info.get("total_distance"))
        duration.append(final_info.get("total_steps_passed_in_goal_range", 0))
        steps.append(final_info.get("steps_passed"))

    #cancel after rewatching failed runs (breaking out of recursion)
    
    
    successes = np.array(successes)
    print("Fehlgeschlagene Start Configs")
    failed_runs = (start_configs[~successes])
    #print(failed_runs) 
    print()
    mean_reward = np.mean(rewards)
    success_rate = np.mean(successes)
    mean_steps = np.mean(steps)
    mean_duration_in_target = np.mean(duration)
    mean_distance = np.mean(distances)
    std_distance = np.std(distances)

    #printing results
    print(f"succes_rate: {success_rate*100}%")
    print(f"mean steps: {mean_steps}")

    env.close()
    if anchor == True:
        return
    if not replay_failures:
        return mean_reward, success_rate, mean_duration_in_target, mean_distance, std_distance
    
    try:
        # Wartet 30 Sekunden auf Input
        answer = inputimeout(prompt='Willst du den Fail nochmal sehen? (y/n): ', timeout=30)
    except TimeoutOccurred:
        # Das passiert nach 30 Sekunden ohne Eingabe
        print("\nZeit abgelaufen! Mache automatisch weiter (Nein).")
        answer = 'n'

    if answer == "yes" or answer ==  "y":
        print("rendering failed episodes")
        test(start_configs= failed_runs, general_config= general_config, timestamp= timestamp, anchor= True, trained_model_path=trained_model_path)
    else:
        print("closing now...")
    
    return mean_reward, success_rate, mean_duration_in_target, mean_distance, std_distance


if __name__ == "__main__":
    import argparse
    from robots.dof3.config import Settings as general_config
    from robots.dof3.test_set import test_start_config

    parser = argparse.ArgumentParser(description="Evaluate a 3DOF policy on the saved test set.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Policy ZIP with adjacent vec_normalize.pkl.")
    source.add_argument("--timestamp", help="Timestamp under models/.")
    parser.add_argument("--no-replay", action="store_true", help="Do not prompt to replay failures.")
    args = parser.parse_args()
    test(start_configs=test_start_config, general_config=general_config,
         timestamp=args.timestamp, trained_model_path=args.model, replay_failures=not args.no_replay)
