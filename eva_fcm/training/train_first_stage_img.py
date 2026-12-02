import torch
torch.use_deterministic_algorithms(False)
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import dataset_builders, load_epoch_sls
from src.lmsfcv2_first_stage import LMSFC_V2
from src.split_checkpoints import get_cttc_weights_path, split_weights
from src.training_config import load_training_config
from utils import (
    AverageMeter,
    MSE_Logs,
    TrainingLogger,
    build_vision_model,
    configure_loss,
    configure_optimizers,
    configure_scheduler,
    format_time,
    load_checkpoint,
    manual_seeds,
    save_checkpoint,
)


sys.path.insert(0, os.environ.get("EVA_FRONT_DIR", "/data/jin1625/eva_front"))
from eva_front_tools import EvaFrontModel


def parse_args(argv):
    parser = argparse.ArgumentParser(description="First-stage training script.")
    # ---------------------- Main Arguments ---------------------------------|
    parser.add_argument(
        "-t", "--task", type=str, required=True, help="Task configuration name"
    )
    parser.add_argument(
        "--setting",
        choices=["multiple_layer", "low_complexity", "cttc", "single_layer"],
        default="multiple_layer",
        help="Feature-transform configuration group",
    )
    parser.add_argument(
        "-c",
        "--config_path",
        type=str,
        default="configs",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument(
        "--lmdb_path",
        type=str,
        default="data/fcm_traindata_fe1",
        help="Dataset path",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="openImage",
        help="dataset, openImage or openImage+pexels",
    )
    parser.add_argument(
        "-o", "--only_model", type=int, default=0, help="Load only model weights"
    )
    parser.add_argument(
        "-savedir", "--savedir", type=str, default="save/1st_stage", help="save_dir"
    )
    parser.add_argument(
        "--cttc_weights_dir", type=str, default=None, help="final CTTC weight dir"
    )
    parser.add_argument(
        "--no_full_save", action="store_true", help="Do not save all checkpoints"
    )
    parser.add_argument("-logdir", "--logdir", type=str, default="log/", help="log_dir")
    parser.add_argument("-n", "--num_workers", type=int, default=4)
    parser.add_argument(
        "--checkpoint", type=str, default="", help="Path to a checkpoint"
    )
    parser.add_argument(
        "--loading_lists",
        type=str,
        default="data/loading_lists",
        help="loading list path",
    )
    args = parser.parse_args(argv)
    return args


def test(
    epoch, test_dataloader, compressor, task_model, criterion, logger, quality, args
):
    compressor.eval()
    device = next(compressor.parameters()).device
    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()

    mse_result = []

    with torch.no_grad():
        for i, x in tqdm(
            enumerate(test_dataloader),
            total=len(test_dataloader),
            desc="Evaluating",
            leave=False,
        ):
            x = x.to(device)
            features = task_model.input_to_features([{"image": x.squeeze(0)}], device)[
                "data"
            ]
            features = [tensor for _, tensor in features.items()]

            out_net = compressor(features, quality=quality)

            mse_val = MSE_Logs(out_net, features, i)
            mse_result.append(mse_val)

            out_criterion = criterion(out_net, features, x.shape, quality)

            aux_loss.update(compressor.aux_loss())
            bpp_loss.update(out_criterion["bpp_loss"])
            loss.update(out_criterion["loss"])
            mse_loss.update(out_criterion["mse_loss"])

    test_metrics = {
        "Test Loss": loss.avg,
        "Test MSE loss": mse_loss.avg,
        "Test Bpp loss": bpp_loss.avg,
        "Test Aux loss": aux_loss.avg,
    }

    logger.log_scalars(test_metrics, epoch, tag=None)

    save_dir = os.path.join(args.logdir, f"{args.task}_MSE")
    os.makedirs(save_dir, exist_ok=True)
    mse_file = os.path.join(save_dir, f"epoch_{epoch}.json")

    with open(mse_file, "w") as f:
        json.dump(mse_result, f, indent=4)

    return loss.avg


def train(
    compressor,
    task_model,
    train_dataset,
    test_dataset,
    args,
    configs,
):
    device = next(compressor.parameters()).device
    criterion = configure_loss(configs["losses"])
    sls_flag = configs["sls_flag"]

    logger = TrainingLogger(log_dir=args.logdir, cfg=configs, task=args.task)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    optimizer, aux_optimizer = configure_optimizers(compressor, configs)
    scheduler, scheduler_is_plateau = configure_scheduler(
        optimizer, configs["scheduler"]
    )

    start_epoch = 0
    lr_history = []

    no_gains = [i < configs["no_gain"] for i in range(configs["total_epochs"])]

    if args.checkpoint:
        print("Loading", args.checkpoint)
        epoch, lr_history = load_checkpoint(
            filepath=args.checkpoint,
            model=compressor,
            optimizer=optimizer,
            aux_optimizer=aux_optimizer,
            scheduler=scheduler,
            device=device,
            only_model=args.only_model,
        )
        start_epoch = epoch + 1
    else:
        epoch, lr_history = -1, []
        os.makedirs("data/loading_lists", exist_ok=True)
        init_name = (
            f"{args.task}_init.pth"
            if args.setting == "multiple_layer"
            else f"{args.setting}_{args.task}_init.pth"
        )
        filepath = f"data/loading_lists/{init_name}"
        save_checkpoint(
            filepath=filepath,
            model=compressor,
            optimizer=optimizer,
            aux_optimizer=aux_optimizer,
            scheduler=scheduler,
            epoch=epoch,
            lr_history=lr_history,
            save_rng_state=True,
        )

    compressor.train()

    for epoch in tqdm(range(start_epoch, configs["total_epochs"]), leave=True):
        # Record current learning rate
        lr_history.append(optimizer.param_groups[0]["lr"])

        train_dataset.set_epoch(epoch)
        if sls_flag:
            sls_list = load_epoch_sls(
                f"{args.loading_lists}/{args.dataset}/sls/epoch_{epoch:03d}.txt"
            )

        iters_per_epoch = len(train_dataset) / args.batch_size
        global_step = int(epoch * iters_per_epoch)

        logger.log_info(f"--- Start Epoch {epoch} ---")

        with tqdm(train_dataloader, leave=False) as tepoch:
            local_step = 0
            start_time = time.time()

            for i, x in enumerate(tepoch):
                sls_number = sls_list[i] if sls_flag else None
                global_step += 1
                local_step += 1
                x = x.to(device)

                with torch.no_grad():
                    features = task_model.input_to_features(
                        [{"image": x.squeeze(0)}], device
                    )["data"]
                    features = [tensor for _, tensor in features.items()]

                optimizer.zero_grad()
                aux_optimizer.zero_grad()

                if no_gains[epoch]:
                    q = -1
                else:
                    q = global_step % configs["quality"]

                out_net = compressor(features, quality=q, sls_number=sls_number)

                out_criterion = criterion(out_net, features, x.shape, q)

                out_criterion["loss"].backward()
                if configs["clip_max_norm"] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        compressor.parameters(), configs["clip_max_norm"]
                    )
                optimizer.step()

                aux_loss = compressor.aux_loss()
                aux_loss.backward()
                aux_optimizer.step()

                # Training log
                if local_step % configs["print_freq"] == 0:
                    elapsed = time.time() - start_time
                    avg_iter_time = elapsed / local_step
                    remaining = avg_iter_time * (iters_per_epoch - local_step)
                    train_metrics = {
                        "Loss": out_criterion["loss"].item(),
                        "MSE": out_criterion["mse_loss"].item(),
                        "Bpp": out_criterion["bpp_loss"].item(),
                        "Aux loss": aux_loss.item(),
                        "ETA": format_time(remaining),
                    }
                    logger.log_scalars(train_metrics, global_step, tag="Train")

                tepoch.set_postfix(
                    loss=out_criterion["loss"].item(),
                    mse=out_criterion["mse_loss"].item(),
                    bpp=out_criterion["bpp_loss"].item(),
                )

            val_loss = test(
                epoch,
                test_dataloader,
                compressor,
                task_model,
                criterion,
                logger,
                quality=configs["quality"] - 1,
                args=args,
            )
            compressor.train()

            os.makedirs(args.savedir, exist_ok=True)

            save_checkpoint(
                filepath=f"{args.savedir}/epoch{epoch}_checkpoint.pth",
                model=compressor,
                optimizer=optimizer,
                aux_optimizer=aux_optimizer,
                scheduler=scheduler,
                epoch=epoch,
                lr_history=lr_history,
                save_rng_state=True,
            )

            if (
                os.path.exists(f"{args.savedir}/epoch{epoch-1}_checkpoint.pth")
                and os.path.exists(f"{args.savedir}/epoch{epoch}_checkpoint.pth")
                and args.no_full_save
            ):
                os.remove(f"{args.savedir}/epoch{epoch-1}_checkpoint.pth")

            # Step scheduler
            if scheduler_is_plateau:
                scheduler.step(val_loss)
            else:
                scheduler.step()
        # end of epoch

    logger.close()

    # split weights
    split_weights(
        compressor.state_dict(),
        result_path=args.savedir,
        task=args.task,
        file_path=f"{args.savedir}/epoch{epoch}_checkpoint.pth",
        setting=args.setting,
    )
    if args.setting == "cttc":
        split_weights(
            compressor.state_dict(),
            result_path=get_cttc_weights_path(
                args.savedir, cttc_weights_dir=args.cttc_weights_dir
            ),
            task=args.task,
            file_path=f"{args.savedir}/epoch{epoch}_checkpoint.pth",
            setting=args.setting,
        )

    # save learning rates
    lr_file = os.path.join(args.logdir, f"learning_rates_{args.task}.json")
    with open(lr_file, "w") as f:
        json.dump(lr_history, f, indent=4)


def main(argv):
    manual_seeds(seed=971231)
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    configs = load_training_config(
        args.config_path, "first_stage.yaml", args.setting, args.task
    )

    print("=" * 50)
    print(f"Dataset load:\t{args.dataset}")
    print(f"Model load:\t{LMSFC_V2.__name__}")
    print(f"Task:\t\t{args.task}")
    print(f"Setting:\t{configs['setting_name']}")
    print("=" * 50)

    train_dataset = dataset_builders[configs["dataset"]["type"]](
        args.lmdb_path,
        args.dataset,
        os.path.join(args.loading_lists, args.dataset),
        configs={**configs["train"], **configs["fedrnet"]},
    )
    test_dataset = dataset_builders[configs["dataset"]["validation_type"]](
        args.lmdb_path, args.task, configs["dataset"]["validation_file"]
    )

    compressor = LMSFC_V2(configs["fedrnet"]).to(device)
    task_model = EvaFrontModel(os.environ.get("EVA_FRONT_W", "/data/jin1625/eva_front/front4.pth"), device)

    train(
        compressor,
        task_model,
        train_dataset,
        test_dataset,
        args,
        {**configs["train"], **configs["logger"], **configs["fedrnet"]},
    )


if __name__ == "__main__":
    main(sys.argv[1:])
