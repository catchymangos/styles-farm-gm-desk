# Styles Farm GM Desk

Daily fantasy hockey dashboard, rebuilt each morning from `fantasy-model/dashboard/build.py` (writes `dashboard/site/index.html`).

Live: https://catchymangos.github.io/styles-farm-gm-desk/

## Page design

`source/dashboard/template.html` is the current page design (Dec 18, 2026 redesign: "What to do today" summary,
plain tab names, shorter pickup cards with the detail behind "See the numbers", calmer styling).
The daily build fills it with data by replacing `/*__DATA__*/null`.

The build runs from the NHL project's `fantasy-model/` folder, so its `dashboard/template.html` must match this file.
Copy this file there before building, or the build republishes the older design.
The rest of `source/` is an older snapshot of the model code and is not kept in step.
