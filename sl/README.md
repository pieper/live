# sl — the SlicerLive app API (prototype)

`dist/slicerlive.js` is the bundle built from `api/` in the SlicerLive repo
(`deno run -A api/build.ts`); `dist/sl.d.ts` is its whole interface. `examples/` are two apps
written against it. A page uses it with no build step:

```html
<script type="module">
  import { sl } from "https://pieper.github.io/live/sl/dist/slicerlive.js";
</script>
```

Prototype: the interface will change, so copy the bundle into an app rather than linking to it
for anything that must keep working.
