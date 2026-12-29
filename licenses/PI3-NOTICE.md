# Pi3 license notice

Pi3's repository-level license is BSD 3-Clause; see `PI3-BSD-3-Clause.txt`.
This does not replace the following notices in individual bundled files:

- `third_party/pi3/models/dinov2/` and the marked attention/block files retain
  Meta's Apache 2.0 notices. The Apache 2.0 text is in `DA3-Apache-2.0.txt`.
- `third_party/pi3/models/layers/pos_embed.py` retains Naver's copyright and
  CC BY-NC-SA 4.0 notice. See `CROCO-LICENSE.txt`, `CROCO-NOTICE.txt` and the
  [complete CC license](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en).

The [upstream π³ camera head](https://github.com/yyfz/Pi3/blob/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/pi3/models/layers/camera_head.py) is excluded from this distribution. It attributes `ResConvBlock` to
  [marepo transformer.py at commit 9a45e2b](https://github.com/nianticlabs/marepo/blob/9a45e2bb07e5bb8cb997620088d352b439b13e0e/transformer/transformer.py#L172).
  The marepo license at that commit covers the referenced transformer file; clauses 3.1 and 3.3 restrict
  source redistribution and derivative works. Its original text is retained
  in `MAREPO-LICENSE.txt`.

The [Pi3 license section](https://github.com/yyfz/Pi3#-license) lists the separately downloaded checkpoints under CC BY-NC 4.0.
