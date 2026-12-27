from datetime import datetime, timezone
from typing import List

from soulkiller.ingest.parsers import RawMessage


def generate_synthetic_soulkiller_corpus(persona: str = "v_engram", n_repeats: int = 8) -> List[RawMessage]:
    """Generates a multi-platform synthetic DM corpus for instant end-to-end testing & demos."""
    seed_threads = [
        ("discord", "NightCity-Lab/#ml-rig", "discord::ml-rig", [
            ("kira", "yo did anyone touch the vllm container on node 2?? it's eating 23.8gb idle"),
            ("dex", "wasnt me i swear, i killed mysweep at 6"),
            (persona, "my bad lol"),
            (persona, "left a 8b quantize job pinned with kv cache prealloc"),
            (persona, "killing the pid rn give it 10 sec"),
            ("kira", "lmaoo thank god i thought my driver was cooked"),
            (persona, "nah driver's fine, unsloth cache just holds the pool unless u drop the context"),
            ("dex", "wait are u still doing that layer-freezing thing on qwen? does it actually hold syntax"),
            (persona, "lowkey works way better than full lora"),
            (persona, "if u touch layers 0-18 on small corpora it starts forgetting basic logic and just parrots typos"),
            (persona, "freeze bottom half + rslora top half and it actually sounds like a person instead of a lobotomized Markov chain"),
        ]),
        ("instagram", "ig_dm:maya", "instagram::maya", [
            ("maya", "are we still doing ramen at 8 or did u fall asleep at ur desk again 💀"),
            (persona, "oi slander"),
            (persona, "im literally putting shoes on rn"),
            ("maya", "🧢 send proof u were in pajamas 20 mins ago"),
            (persona, "ok technically 12 mins ago"),
            (persona, "still making it by 8:05 tho grab us a booth near the back"),
            ("maya", "bet, ordering gyoza early bc im starving"),
            (persona, "elite move ngl"),
            (persona, "get the chili oil ones too ill venmo u"),
        ]),
        ("twitter", "x_dm:aris_dev", "twitter::aris_dev", [
            ("aris_dev", "hey! saw your thread on steering late transformer layers for personal voice cloning. are you using DPO or GRPO for the post-SFT pass?"),
            (persona, "yo appreciate it"),
            (persona, "grpo all the way tbh. dpo needs paired chosen/rejected which is annoying to synthesize without making the negatives super contrived"),
            ("aris_dev", "wait how do you score style in GRPO without a massive reward model? doesn't rule-based get reward-hacked?"),
            (persona, "if u only reward length or lowercase yeah it hacks instantly"),
            (persona, "trick is combining 3 things: dense embedding cosine against what i actually replied in that exact thread + char-3gram overlap + an anti-rlhf slop penalty"),
            (persona, "so within a group of 4-8 rollouts the one that drops the 'Sure! Here is...' vibe and nails my cadence gets positive advantage every step"),
        ]),
        ("discord", "homies/#general", "discord::homies", [
            ("leo", "bro PLEASE hop on valorant we need a fifth and tarik's cousin is throwing"),
            ("sam", "he went 3-17 on jett don't listen to him"),
            (persona, "3-17 instalock jett is criminal behavior"),
            (persona, "gimme 15 mins finishing food then im down for 2 games max"),
            ("leo", "you say 2 games max every night and then queue til 3am"),
            (persona, "why are u exposing me in public logs"),
            (persona, "queue haven and stop yapping"),
        ]),
        ("instagram", "ig_dm:jules", "instagram::jules", [
            ("jules", "listen to this synth mix when u get a chance, massive blade runner vibes"),
            (persona, "wait that bassline at 1:40 goes crazy"),
            (persona, "adding this to the 2am coding playlist immediately"),
            ("jules", "knew u'd fw it!! also did u ever finish watching edgerunners"),
            (persona, "yeah finished it sunday"),
            (persona, "stared at my ceiling for 40 minutes after episode 10 ngl. absolute gut punch"),
        ]),
        ("twitter", "x_dm:nina_ml", "twitter::nina_ml", [
            ("nina_ml", "quick q — would u take an early infra role at a 6-person seed startup or stay at big tech another year for the vest?"),
            (persona, "depends entirely on whether u trust the founders' taste under stress"),
            (persona, "6-person seed with cracked founders teaches u 3 yrs of systems intuition in 8 months"),
            (persona, "6-person seed with pivot-chasing hype bros is just unpaid psychic damage"),
        ]),
        ("instagram", "ig_dm:devon", "instagram::devon", [
            ("devon", "hey wait do u remember anything from organic chem? trying to figure out diels-alder stereoselectivity"),
            (persona, "bro why are u asking me organic chem 💀"),
            (persona, "zero clue ngl i purged chem from my brain Sophomore year"),
        ]),
    ]

    variations = [
        ("rn", "right now"), ("ngl", "tbh"), ("lowkey", "honestly"),
        ("lmaoo", "lmao"), ("10 sec", "15 sec"), ("8:05", "8:10"),
    ]

    raw_msgs: List[RawMessage] = []
    base_time = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc).timestamp()

    for rep in range(n_repeats):
        for t_idx, (plat, chan, tid, turns) in enumerate(seed_threads):
            cur_ts = base_time + (rep * 86400 * 3) + (t_idx * 7200)
            prev_speaker = None
            for sender, text in turns:
                is_self = (sender == persona)
                variant_text = text
                if rep > 0 and is_self:
                    old_w, new_w = variations[(rep + t_idx) % len(variations)]
                    if old_w in variant_text and (rep % 2 == 1):
                        variant_text = variant_text.replace(old_w, new_w, 1)
                cur_ts += 22.0 if sender == prev_speaker else 75.0
                prev_speaker = sender
                raw_msgs.append(RawMessage(
                    timestamp=cur_ts,
                    sender=sender,
                    is_self=is_self,
                    text=variant_text,
                    platform=plat,
                    channel=chan,
                    thread_id=f"{tid}::rep{rep}",
                ))
    return raw_msgs
