import os
import sys


def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="microsoft/TRELLIS-image-large")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    return args


def run():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # flash-attn may be unavailable in some environments; xformers is already installed in this project.
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")

    # Make sure `from trellis...` works.
    trellis_repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "thirdparties", "TRELLIS")
    )
    sys.path.insert(0, trellis_repo_root)

    from PIL import Image
    import imageio
    import trimesh
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import render_utils, postprocessing_utils

    exp_dir = os.path.abspath(args.exp_dir)
    object_image_path = os.path.join(exp_dir, "processed", "object_image.png")
    if not os.path.isfile(object_image_path):
        raise FileNotFoundError(f"Missing object image: {object_image_path}")

    out_object_dir = os.path.join(exp_dir, "object")
    os.makedirs(out_object_dir, exist_ok=True)

    gaussian_ply_path = os.path.join(out_object_dir, "gs_model.ply")
    mesh_obj_path = os.path.join(out_object_dir, "model.obj")
    gaussian_mp4_path = os.path.join(out_object_dir, "vis_3dgs.mp4")
    mesh_mp4_path = os.path.join(out_object_dir, "vis_mesh.mp4")

    if (
        os.path.isfile(gaussian_ply_path)
        and os.path.isfile(mesh_obj_path)
        and os.path.isfile(gaussian_mp4_path)
        and os.path.isfile(mesh_mp4_path)
    ):
        return

    pipeline = TrellisImageTo3DPipeline.from_pretrained(args.model_name)
    pipeline.cuda()

    image = Image.open(object_image_path)
    if image.mode != "RGBA":
        try:
            image = image.convert("RGBA")
        except Exception:
            pass

    print(f"[{object_image_path}] Running TRELLIS initial object reconstruction...")
    outputs = pipeline.run(
        image,
        seed=args.seed,
        formats=["gaussian", "mesh"],
        preprocess_image=True,
    )

    outputs["gaussian"][0].save_ply(gaussian_ply_path)

    glb = postprocessing_utils.to_glb(
        outputs['gaussian'][0],
        outputs['mesh'][0],
        # Optional parameters
        simplify=0.95,          # Ratio of triangles to remove in the simplification process
        texture_size=1024,      # Size of the texture used for the GLB
    )
    glb.export(mesh_obj_path)

    gs_video = render_utils.render_video(outputs["gaussian"][0])["color"]
    imageio.mimsave(gaussian_mp4_path, gs_video, fps=30)
    mesh_video = render_utils.render_video(outputs["mesh"][0])["normal"]
    imageio.mimsave(mesh_mp4_path, mesh_video, fps=30)

    first_frame = gs_video[0]
    imageio.imwrite(os.path.join(out_object_dir, "rendered.png"), first_frame)

    torch.cuda.empty_cache()


if __name__ == "__main__":
    run()

