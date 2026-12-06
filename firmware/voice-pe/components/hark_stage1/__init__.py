from pathlib import Path

from esphome import automation
import esphome.codegen as cg
from esphome.components import microphone, ota
import esphome.config_validation as cv
from esphome.const import CONF_ID, CONF_MICROPHONE

AUTO_LOAD = ["ring_buffer"]
DEPENDENCIES = ["microphone"]
CODEOWNERS = ["@hark"]

CONF_MODEL_FILE = "model_file"
CONF_DEFAULT_PACKET_FILE = "default_packet_file"
CONF_DEFAULT_PHRASE = "default_phrase"
CONF_THRESHOLD = "threshold"
CONF_HOLD_FRAMES = "hold_frames"
CONF_PREROLL_MS = "preroll_ms"
CONF_TASK_CORE = "task_core"
CONF_AUTO_START = "auto_start"
CONF_ON_WAKE_WORD_DETECTED = "on_wake_word_detected"

hark_stage1_ns = cg.esphome_ns.namespace("hark_stage1")
HarkStage1 = hark_stage1_ns.class_("HarkStage1", cg.Component)

CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(HarkStage1),
            cv.Optional(CONF_MICROPHONE, default={}): microphone.microphone_source_schema(
                min_bits_per_sample=16,
                max_bits_per_sample=16,
                min_channels=1,
                max_channels=1,
            ),
            cv.Required(CONF_MODEL_FILE): cv.file_,
            cv.Optional(CONF_DEFAULT_PACKET_FILE): cv.file_,
            cv.Optional(CONF_DEFAULT_PHRASE, default="Okay PAI"): cv.string,
            cv.Optional(CONF_THRESHOLD, default=0.65): cv.float_range(min=-2.0, max=5.0),
            cv.Optional(CONF_HOLD_FRAMES, default=-1): cv.int_range(min=-1, max=16),
            cv.Optional(CONF_PREROLL_MS, default=1750): cv.int_range(min=500, max=2000),
            cv.Optional(CONF_TASK_CORE, default=1): cv.int_range(min=-1, max=1),
            cv.Optional(CONF_AUTO_START, default=False): cv.boolean,
            cv.Optional(CONF_ON_WAKE_WORD_DETECTED): automation.validate_automation(
                single=True
            ),
        }
    ).extend(cv.COMPONENT_SCHEMA),
    cv.only_on_esp32,
)

FINAL_VALIDATE_SCHEMA = cv.Schema(
    {
        cv.Required(CONF_MICROPHONE): microphone.final_validate_microphone_source_schema(
            "hark_stage1", sample_rate=16000
        ),
    },
    extra=cv.ALLOW_EXTRA,
)


def _emit_incbin(sym_prefix: str, file_path: Path) -> str:
    abs_path = file_path.resolve().as_posix().replace("\\", "\\\\").replace('"', '\\"')
    return (
        f'extern "C" {{\n'
        f"  extern const uint8_t {sym_prefix}_start[];\n"
        f"  extern const uint8_t {sym_prefix}_end[];\n"
        f"}}\n"
        f'asm(\n'
        f'  ".section .rodata\\n"\n'
        f'  ".balign 16\\n"\n'
        f'  ".global {sym_prefix}_start\\n"\n'
        f'  "{sym_prefix}_start:\\n"\n'
        f'  ".incbin \\"{abs_path}\\"\\n"\n'
        f'  ".global {sym_prefix}_end\\n"\n'
        f'  "{sym_prefix}_end:\\n"\n'
        f'  ".previous\\n"\n'
        f");\n"
    )


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)

    mic_source = await microphone.microphone_source_to_code(config[CONF_MICROPHONE])
    cg.add(var.set_microphone_source(mic_source))

    cg.add_define("USE_HARK_STAGE1")
    ota.request_ota_state_listeners()

    id_str = str(config[CONF_ID])
    model_sym = f"hark_v4_model_{id_str}"
    model_path = Path(config[CONF_MODEL_FILE])
    cg.add_global(cg.RawStatement(_emit_incbin(model_sym, model_path)))
    cg.add(
        var.set_model_data(
            cg.RawExpression(model_sym + "_start"),
            cg.RawExpression(f"static_cast<size_t>({model_sym}_end - {model_sym}_start)"),
        )
    )

    if pkt_file := config.get(CONF_DEFAULT_PACKET_FILE):
        pkt_sym = f"hark_v4_pkt_{id_str}"
        cg.add_global(cg.RawStatement(_emit_incbin(pkt_sym, Path(pkt_file))))
        cg.add(
            var.set_default_packet(
                config[CONF_DEFAULT_PHRASE],
                cg.RawExpression(pkt_sym + "_start"),
                cg.RawExpression(f"static_cast<size_t>({pkt_sym}_end - {pkt_sym}_start)"),
            )
        )

    cg.add(var.set_threshold(config[CONF_THRESHOLD]))
    cg.add(var.set_hold_frames_override(config[CONF_HOLD_FRAMES]))
    cg.add(var.set_preroll_ms(config[CONF_PREROLL_MS]))
    cg.add(var.set_task_core(config[CONF_TASK_CORE]))
    cg.add(var.set_auto_start(config[CONF_AUTO_START]))

    if on_ww := config.get(CONF_ON_WAKE_WORD_DETECTED):
        await automation.build_automation(
            var.get_wake_word_detected_trigger(),
            [(cg.std_string, "phrase"), (cg.float_, "score")],
            on_ww,
        )


HARK_STAGE1_ACTION_SCHEMA = cv.Schema({cv.GenerateID(): cv.use_id(HarkStage1)})

automation.register_apply_action(
    "hark_stage1.start",
    HARK_STAGE1_ACTION_SCHEMA,
    automation.ApplyCall("start()"),
)
automation.register_apply_action(
    "hark_stage1.stop",
    HARK_STAGE1_ACTION_SCHEMA,
    automation.ApplyCall("stop()"),
)
automation.register_apply_condition(
    "hark_stage1.is_running",
    HARK_STAGE1_ACTION_SCHEMA,
    "is_running()",
)
