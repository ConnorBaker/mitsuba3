#include <mitsuba/render/emitter.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/python/python.h>

MI_PY_EXPORT(EmitterExtras) {
    auto e = nb::enum_<EmitterFlags>(m, "EmitterFlags", nb::is_arithmetic(), D(EmitterFlags))
        .def_value(EmitterFlags, Empty)
        .def_value(EmitterFlags, DeltaPosition)
        .def_value(EmitterFlags, DeltaDirection)
        .def_value(EmitterFlags, Infinite)
        .def_value(EmitterFlags, Surface)
        .def_value(EmitterFlags, SpatiallyVarying)
        .def_value(EmitterFlags, Invisible)
        .def_value(EmitterFlags, Portal)
        .def_value(EmitterFlags, SamplesTexture)
        .value("NoShadow", EmitterFlags::NoShadow, "Unobstructed next-event shadow connection.")
        .value("NoBsdfSampling", EmitterFlags::NoBsdfSampling, "Continuous next-event emitter only.")
        .def_value(EmitterFlags, DistanceFalloff)
        .def_value(EmitterFlags, NeeBounceLimit)
        .value("CyclesSpotInterior", EmitterFlags::CyclesSpotInterior, "Finite spotlight with inward interior emission.")
        .value("FiniteDisk", EmitterFlags::FiniteDisk, "Finite directional disk with reciprocal MIS.")
        .def_value(EmitterFlags, Delta);
}
