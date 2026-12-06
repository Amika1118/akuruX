import torch
from trl import SFTConfig,SFTTrainer
from transformers.trainer_utils import get_last_checkpoint
from config import *
from data import read_annotations,split_rows,make_dataset
from model import compute_dtype,lora_config,processor,quant_config,supports_native_bf16

def _ensure_safe_chunked_logprob():
    """Disable TRL's mixed-dtype addmm path if this GPU cannot run it."""
    unsupported = []
    for dtype in (torch.float16, torch.bfloat16):
        try:
            acc = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
            a = torch.zeros((1, 1), device="cuda", dtype=dtype)
            b = torch.zeros((1, 1), device="cuda", dtype=dtype)
            torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
        except (RuntimeError, NotImplementedError):
            unsupported.append(dtype)

    if unsupported:
        try:
            import trl.kernels.chunked_logprob as chunked_logprob
        except ImportError as exc:
            raise RuntimeError(
                "This GPU cannot run TRL's mixed-precision log-probability kernel. "
                "Install a compatible TRL version before training."
            ) from exc
        if not hasattr(chunked_logprob, "_MM_OUT_DTYPE"):
            raise RuntimeError(
                "The installed TRL version has no supported fallback for this GPU's "
                "mixed-precision log-probability kernel."
            )
        chunked_logprob._MM_OUT_DTYPE = False
        print(
            "Using TRL's float32 log-probability fallback; unsupported input "
            f"dtypes on this GPU: {unsupported}"
        )

def train(csv_path):
    if not torch.cuda.is_available(): raise RuntimeError("Select Runtime > Change runtime type > GPU.")
    rows=read_annotations(csv_path); train_rows,val_rows=split_rows(rows)
    train_ds=make_dataset(train_rows,SYSTEM_PROMPT,USER_PROMPT)
    val_ds=make_dataset(val_rows,SYSTEM_PROMPT,USER_PROMPT)
    use_bf16=supports_native_bf16(); dtype=compute_dtype()
    _ensure_safe_chunked_logprob()
    proc=processor(); qconfig=quant_config()
    args=SFTConfig(output_dir=str(OUT_DIR/"checkpoints"),num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,learning_rate=LR,
        lr_scheduler_type="cosine",warmup_ratio=.03,weight_decay=.01,
        logging_steps=5,eval_strategy="epoch",save_strategy="epoch",
        save_total_limit=2,load_best_model_at_end=True,metric_for_best_model="eval_loss",
        greater_is_better=False,prediction_loss_only=True,
        fp16=not use_bf16,
        bf16=use_bf16,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},optim="paged_adamw_8bit",
        max_length=None,packing=False,report_to="none",remove_unused_columns=False,
        dataloader_num_workers=0,model_init_kwargs={
          "torch_dtype":dtype,
          "device_map":"auto","quantization_config":qconfig,"attn_implementation":"sdpa"})
    trainer=SFTTrainer(model=MODEL_ID,args=args,train_dataset=train_ds,eval_dataset=val_ds,
        processing_class=proc,peft_config=lora_config())
    trainable_params=[p for p in trainer.model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable adapter parameters were created.")
    if not use_bf16:
        low_precision_count=sum(p.dtype != torch.float32 for p in trainable_params)
        for parameter in trainable_params:
            if parameter.dtype != torch.float32:
                parameter.data=parameter.data.to(dtype=torch.float32)
        if low_precision_count:
            print(f"Converted {low_precision_count} trainable adapter tensors to float32 for FP16 training.")
    trainable_dtypes=sorted({str(p.dtype) for p in trainable_params})
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | "
        f"fp16={args.fp16} | bf16={args.bf16} | "
        f"trainable parameter dtypes={trainable_dtypes}"
    )
    trainer.model.print_trainable_parameters()
    last_checkpoint=get_last_checkpoint(str(OUT_DIR/"checkpoints"))
    if last_checkpoint:
        print(f"Resuming training from checkpoint: {last_checkpoint}")
    train_metrics=trainer.train(resume_from_checkpoint=last_checkpoint)
    eval_metrics=trainer.evaluate()
    trainer.model.save_pretrained(str(ADAPTER_DIR)); proc.save_pretrained(str(ADAPTER_DIR))
    (ADAPTER_DIR/"base_model.txt").write_text(MODEL_ID,encoding="utf-8")
    return train_metrics,eval_metrics
