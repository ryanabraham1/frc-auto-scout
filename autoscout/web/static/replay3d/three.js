// The one place the 3D library is loaded from. Every other file imports "./three.js". Here it is our own copy
// (vendor/, three.js r170, MIT), so the dashboard works with no internet; the scouting app's copy of this folder has
// its own three.js file that takes the npm package instead.
export * from "./vendor/three.module.min.js";
