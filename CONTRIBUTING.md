# Contributing to Hark

PRs are welcome! If you're planning something bigger,
please open an issue first so we can talk about it.

## A few things to keep in mind

- Hark is zero-shot. Please avoid hardcoding exceptions
  or tuning detection for specific wake words.
- Hark supports 8 languages. Keep that in mind when
  changing how phrases are processed.
- Everything should run locally, and a Raspberry Pi
  is a perfectly reasonable machine to run Hark on.
  Please keep dependencies and resource usage in mind.
- Parts of the engine also run in the browser and on
  ESP32 devices. Check whether your changes affect those.

## Testing

If you're changing detection behavior, I'd love to see
some before and after results. Both missed wake words
and false triggers matter.

You don't need to run a 24-hour benchmark. Trying your
wake word from across the room with some music playing
is already really useful.

## AI-assisted contributions

Feel free to use AI tools. I use them myself.
Just make sure you understand and have tested the code
you're submitting.
