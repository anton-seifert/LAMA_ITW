if __name__ == "__main__":
    from shared.viewer import prefer_x11
    prefer_x11()

from pathlib import Path
from shared.models import model_paths, output_path
from stable_baselines3 import PPO, TD3, DDPG, SAC 
import os
import time
from typing import Optional
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecVideoRecorder, VecNormalize
from shared.utils import collect_and_plot
import matplotlib
matplotlib.use('Agg')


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
    "test_robot_3DOF.xml" : DOF3_env,
}


def render(config: Optional[dict] = None, 
           robot_model_path: Optional[str] = None, 
           trained_model_path: Optional[str] = None, 
           render_mode: Optional[str] = None,  # 'human' oder 'video'
           timestamp: Optional[str] = None,
           start_config=None,
           speed: float = 1.0,
           ):

    # --- 1. Konfiguration laden ---
    config = dict(config)
    if robot_model_path is not None:
        config["robot_model_path"] = str(robot_model_path)
    algo = config.get("algo")
    
    # Priority: Funktions-Argument > Config-Datei > Default
    if timestamp is None:
        timestamp = config.get("timestamp")

    if render_mode is None:
        render_mode = config.get("render_mode", "human")

    trained_model_path, stats_path = model_paths(config, timestamp, trained_model_path)
    if config.get("robot") == "conti":
        from robots.conti.replay import replay
        if robot_model_path is not None:
            raise ValueError("Continuum replay requires the checkpoint's robot.xml.")
        return replay(trained_model_path, case=start_config, mode=render_mode, speed=speed)

    Env_Class = ENV_MAP[Path(config["robot_model_path"]).name]
    target_angle_check = config.get("target_angle_check")
    
    
    
    print(f"running {trained_model_path}")
    print(f"TIMESTAMP: {timestamp}")
    Algo_Class = ALGO_MAP[algo]

    
    # Standard-Werte für "Human"
    env_render_mode = "human"  # Das, was wir an die Klasse übergeben
    use_video_wrapper = False
    sleep_time = 0.03        # Damit man im Viewer was erkennt (ca. 60-100 FPS)

    # Anpassung für "Video"
    if render_mode == "video":
        print("Modus: VIDEO-AUFNAHME (Headless)")
        env_render_mode = "rgb_array" # Wichtig für den Wrapper!
        use_video_wrapper = True
        sleep_time = 0                # Video soll so schnell wie möglich rendern
    else:
        print("Modus: LIVE VIEWER")

    # --- 3. Environment erstellen ---
    # make vec env with rifght env_render_mode
    env_kwargs = {"config": config, "render_mode": env_render_mode}
    if Env_Class is DOF3_env:
        env_kwargs["target_angle"] = target_angle_check
    env = make_vec_env(
    Env_Class, 
    n_envs=1, 
    env_kwargs=env_kwargs # render_mode ist für Video wichtig
    )

    #normalize_vec_env  
    if os.path.exists(stats_path):
        print(f"Lade Normalisierungs-Stats von {stats_path}...")
        env = VecNormalize.load(stats_path, env)
        env.training = False     # Keine Updates der Statistik mehr (frieren)
        env.norm_reward = False  # Wir wollen echte Rewards sehen, keine skalierten
    else:
        print("WARNUNG: Keine VecNormalize Stats gefunden! Roboter könnte zucken.")

    # Falls Video gewünscht -> Wrapper drumwickeln
    if use_video_wrapper:
        video_folder = str(output_path(config, "videos", timestamp)) if config.get("output_root") else f"videos/{algo}_{timestamp}"
        
        # VecVideoRecorder funktioniert anders als der Gym RecordVideo!
        # Er braucht die Länge in Steps, nicht Episoden.
        env = VecVideoRecorder(
            env,
            video_folder=video_folder,
            record_video_trigger=lambda step: step == 0, # Nimmt ab dem allerersten Step auf
            video_length=2000, # Maximale Länge des Videos (in Steps)
            name_prefix="render_video"
    )
    # --- 4. Modell laden & Loop ---
    #model_path must bei vecnorm
    model = Algo_Class.load(trained_model_path, env = env, device="cpu")
    if start_config is not None:
        env.env_method("set_reset_options", start_config)
        if isinstance(start_config, dict) and "seed" in start_config:
            env.seed(start_config["seed"])
    obs = env.reset()
    done = False
    plot_context = {'fig': None, 'axes': None, 'lines': {}}

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        
        obs, reward, done, info = env.step(action)

 
        data_dict_rewards = info[0]["rewards"] if "rewards" in info[0] else env.env_method("get_rewards")[0]
        data_distance = info[0]['distance']
        #qpos_only = obs['agent'][:3]
        #print(qpos_only)

        data_dict = {          
        "Distance": data_distance,
        #"Agent_Pos":qpos_only,
        "Total_Reward":reward,
        }
        data_dict |= data_dict_rewards


        collect_and_plot(data_dict, context=plot_context)

        if done[0]:

            #info[0] weil env immer ne list an envs wieder gibt
            print()
            print(f'"start_pos": {info[0].get("start_pos")},')
            print(f'"start_vel": {info[0].get("start_vel")},')
            print(f'"target_pos": {info[0]["target"]}')
            print()
            print(f"tcp: {info[0]['tcp']}")     
            print(f"distance: {info[0]['distance']}")
            print(f"energy: {info[0]['energy']}")
            print(f"steps passed: {info[0]['steps_passed']}")
            print(f"truncated because of no distance improvement: {info[0]['truncated_distance']}")
            print(f"total_reward: {reward}")
            print(f"steps passed in goal space: {info[0].get('total_steps_passed_in_goal_range')}")
            print(f"floor crash: {info[0].get('floor_crash')}")
            print(f"terminated: {info[0].get('stayed_in_target')}")




        # --- 5. Dynamisches Warten ---
        if sleep_time > 0:
            time.sleep(sleep_time)
    save_dir = str(output_path(config, "render_infos", timestamp)) if config.get("output_root") else f"models/render_infos/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    save_path = f"{save_dir}/render_plot.png"

    collect_and_plot({}, context=plot_context, save_path=save_path)
    # WICHTIG: Environment schließen (speichert das Video final ab)
    time.sleep(10)
    env.close()
    
    if use_video_wrapper:
        print(f"Video gespeichert in: {os.path.abspath(video_folder)}")

if __name__ == "__main__":
    import argparse
    import importlib
    
    parser = argparse.ArgumentParser(description="Render a trained robot policy.")
    parser.add_argument("robot", choices=("dof2", "dof3", "conti"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Policy ZIP; vec_normalize.pkl is loaded from the same directory.")
    source.add_argument("--timestamp", help="Run timestamp under logs/conti/ or the rigid-arm models folder.")
    parser.add_argument("--mode", choices=("human", "video", "timeline"), default="human")
    parser.add_argument("--speed", type=float, default=1., help="Conti playback factor, e.g. 0.25.")
    args = parser.parse_args()
    if args.robot != "conti" and (args.speed != 1. or args.mode == "timeline"):
        parser.error("--speed and --mode timeline are available for Conti only.")
    if args.robot == "conti":
        from robots.conti.settings import get_config
        config = {"robot": "conti"} if args.model else get_config()
    else:
        config = importlib.import_module(f"robots.{args.robot}.config").Settings
    render(config=config, trained_model_path=args.model, timestamp=args.timestamp, render_mode=args.mode, speed=args.speed)
