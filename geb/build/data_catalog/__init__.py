"""Data catalog for predefined datasets in GEB."""

import inspect
import logging
import os
from pathlib import Path
from typing import Any

from geb.workflows.io import apply_shared_permissions

from .aquastat import AQUASTAT
from .ar6 import AR6
from .base import Adapter
from .climrisk import CLIMRISK
from .cmip6 import CMIP6
from .coast_rp import CoastRP
from .cwatm_water_demand import CWATMIndustryWaterDemand, CWATMLivestockWaterDemand
from .deltadtm import DeltaDTM
from .destination_earth import DestinationEarth
from .earth_data import GlobalSoilRegolithSediment
from .ecmwf import ECMWFForecasts
from .ecmwf_geopotential import ECMWFGeopotential
from .esa_cci_land_cover_pft import ESACCILandCoverPFT
from .esa_worldcover import ESAWorldCover
from .fabdem import Fabdem as Fabdem
from .fao import FAOSTAT, GMIA
from .fathomdem import FathomDem
from .field_boundaries import FieldBoundaries
from .flood_damage_model import (
    GeulFloodDamageModel,
    GlobalFloodDamageModel,
)
from .flopros import FLOPROS as FLOPROS
from .fluxnet import Fluxnet
from .forest_restoration import ForestRestorationPotential
from .frankfurter_currencies import FRANKFURTER
from .gadm import GADM, GADM28
from .gebco import GEBCO
from .glhymps import GLHYMPS
from .global_data_lab import GlobalDataLabShapefile
from .global_exposure_model import GlobalExposureModel
from .global_ocean_mean_dynamic_topography import GlobalOceanMeanDynamicTopography
from .global_preferences_survey import GlobalPreferencesSurvey
from .globgm import GlobGM, GlobGMDEM
from .glopop_sg import GLOPOP_SG
from .grdc import GRDC
from .grdc_caravan import GRDCCaravan
from .grow import GROW
from .gtsm import GTSM, GTSM_timeseries
from .hwsd import HWSD2
from .hydrolakes import HydroLakes
from .input4mips import INPUT4MIPS
from .koppen_geiger import KoppenGeiger
from .lisflood import LISFLOOD
from .lowder import Lowder
from .merit_basins import MeritBasinsCatchments, MeritBasinsRivers
from .merit_hydro import MeritHydroDir, MeritHydroElv
from .mirca2000 import MIRCA2000
from .mirca_os_admin_boundaries import MIRCAOSAdminBoundaries
from .mirca_os_crop_calendar import MIRCAOSCropCalendar
from .mirca_os_harvested_grids import MIRCAOSHarvestedGrids
from .mswep import MSWEPPrecipitation as MSWEPPrecipitation
from .oecd import OECD
from .open_building_map import OpenBuildingMap
from .open_street_map import OpenStreetMap
from .osm_data import OpenStreetMapCoastlines, OpenStreetMapLandPolygons
from .soilgrids import SoilGridsV1, SoilGridsV2
from .superwell import GCAMElectricityRates
from .sword import Sword
from .undp import HumanDevelopmentIndex
from .wekeo_copernicus import WEkEOCopernicus
from .why_map import WhyMap
from .wokam import WOKAM
from .world_bank import WorldBankData
from .worldfloods import WorldFloodsV2

data_catalog: dict[str, dict[str, Any]] = {
    "mswep_precipitation": {
        "adapter": MSWEPPrecipitation(
            folder="mswep_precipitation",
            filename="precipitation.zarr",
            local_version=1,
            cache="global",
        ),
        "url": os.getenv("MSWEP_URL"),
        "source": {
            "name": "MSWEP Precipitation",
            "author": "GloH2O / Hylke Beck",
            "license": "CC BY-NC 4.0",
            "url": "https://www.gloh2o.org/",
        },
    },
    "input4mips": {
        "adapter": INPUT4MIPS(),
        "url": "https://esgf-node.ornl.gov/thredds/fileServer/user_pub_work/input4MIPs/",
        "source": {
            "name": "input4MIPS",
            "author": "Malte Meinshausen, Elisabeth Vogel",
            "year": "2016",
            "url": "https://metagrid.esgf-west.org/search/input4mips/",
            "license": "CC BY-SA 4.0",
            "data_doi": "10.22033/ESGF/input4MIPs.10453",
            "institution": "Earth System Grid Federation",
        },
    },
    "era5": {
        "adapter": DestinationEarth(),
        "url": None,
        "source": {"name": "ERA5", "author": "ECMWF", "license": "CC BY 4.0"},
    },
    "ecmwf_geopotential": {
        "adapter": ECMWFGeopotential(
            folder="ecmwf_geopotential",
            filename="geo_1279l4_0.1x0.1.grib2_v4_unpack.nc",
            local_version=1,
            cache="global",
        ),
        "url": "https://confluence.ecmwf.int/download/attachments/140385202/geo_1279l4_0.1x0.1.grib2_v4_unpack.nc?version=1&modificationDate=1591983422003&api=v2",
        "source": {
            "name": "ECMWF ERA5-Land geopotential",
            "author": "ECMWF",
            "url": "https://confluence.ecmwf.int/display/CKB/ERA5-Land%3A+data+documentation#ERA5Land:datadocumentation-parameterlistingParameterlistings",
            "license": "CC BY 4.0",
        },
    },
    "ar6": {
        "adapter": AR6(
            folder="ar6",
            filename="ar6-regional-confidence.zip",
            local_version=1,
            cache="global",
        ),
        "url": "https://zenodo.org/records/6382554/files/ar6-regional-confidence.zip?download=1",
        "source": {
            "name": "IPCC AR6 Sea Level Projections",
            "author": "IPCC",
            "url": "https://doi.org/10.5281/zenodo.6382554",
            "license": "Creative Commons Attribution 4.0 International",
        },
    },
    "climrisk": {
        "adapter": CLIMRISK(
            folder="climrisk",
            local_version=1,
            filename="",
            cache="local",
        ),
        "url": "placeholder",
        "source": {
            "name": "CLIMRISK",
            "author": "Estrada et al. (2021)",
            "paper_doi": "https://doi.org/10.1111/nyas.14652",
            "license": "Not public",
            "url": "placeholder",
        },
    },
    "frankfurter_currencies": {
        "adapter": FRANKFURTER(
            folder="frankfurter_currencies",
            local_version=1,
            filename="frankfurter_usd_2020_01.csv",
            cache="global",
        ),
        "url": "https://api.frankfurter.dev/v2/rates",
        "source": {
            "name": "Frankfurter Exchange Rates",
            "author": "Hakan Ensari",
            "year": "2024",
            "url": "https://frankfurter.dev",
            "license": "MIT",
            "data_doi": None,
            "institution": "Frankfurter / European Central Bank",
        },
    },
    "ecmwf_forecasts": {
        "adapter": ECMWFForecasts(
            folder="ecmwf_forecasts",
            filename="ecmwf_{forecast_date}_{forecast_model}_{forecast_resolution}_{forecast_horizon}h_{forecast_timestep_hours}h.grb",
            local_version=1,
            cache="local",
        ),
        "url": None,
        "source": {
            "name": "ECMWF Forecasts",
            "author": "ECMWF",
            "url": "https://www.ecmwf.int/en/forecasts/access-forecasts/access-archive-datasets",
            "license": "https://www.ecmwf.int/en/forecasts/accessing-forecasts/licences-available",
        },
    },
    "soilgridsv1": {
        "adapter": SoilGridsV1(),
        "url": "https://files.isric.org/soilgrids/former/2017-03-10/data/{variable}.tif",
        "source": {
            "name": "SoilGrids V1",
            "author": "ISRIC - World Soil Information",
            "license": "CC BY 4.0",
            "url": "https://soilgrids.org",
            "version": "2017",
            "paper_doi": "10.1371/journal.pone.0169748",
        },
    },
    "soilgridsv2": {
        "adapter": SoilGridsV2(),
        "url": "https://files.isric.org/soilgrids/latest/data/{variable}/{variable}_{depth}_mean.vrt",
        "source": {
            "name": "SoilGrids V2",
            "author": "ISRIC - World Soil Information",
            "license": "CC BY 4.0",
            "url": "https://soilgrids.org",
            "version": "2020",
            "paper_doi": "10.5194/soil-2020-65",
        },
    },
    "forest_restoration_potential": {
        "adapter": ForestRestorationPotential(
            folder="forest_restoration_potential",
            local_version=1,
            filename="restoration_potential.tif",
            cache="global",
        ),
        "url": "https://www.research-collection.ethz.ch/bitstreams/77c1863d-b9b0-417e-8e49-d13079fb7825/download",
        "source": {
            "name": "Forest Restoration Potential",
            "author": "Bastin, Jean-François et al.",
            "url": "https://www.research-collection.ethz.ch/entities/researchdata/7234f0a1-e37d-4362-99e9-d0e6e75793dc",
            "license": "In Copyright - Non-Commercial Use Permitted",
            "doi": "10.3929/ethz-b-000350258",
            "year": "2019",
        },
    },
    "lisflood_crop_group_number_forest": {
        "adapter": LISFLOOD(
            folder="lisflood",
            local_version=1,
            filename="cropgrpn_f_Global_03min.nc",
            cache="global",
        ),
        "url": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/LISFLOOD_static_and_parameter_maps_for_GloFAS/v1.1.1_OS-LISFLOOD-v4.x/Vegetation_properties/cropgrpn_f_Global_03min.nc",
        "source": {
            "name": "LISFLOOD Vegetation Properties - Crop Group Number (forest)",
            "author": "European Commission, Joint Research Centre (JRC)",
            "license": "CC BY 4.0",
            "url": "https://data.jrc.ec.europa.eu/dataset/f572c443-7466-4adf-87aa-c0847a169f23",
        },
    },
    "lisflood_crop_group_number_grassland_like": {
        "adapter": LISFLOOD(
            folder="lisflood",
            local_version=1,
            filename="cropgrpn_o_Global_03min.nc",
            cache="global",
        ),
        "url": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/LISFLOOD_static_and_parameter_maps_for_GloFAS/v1.1.1_OS-LISFLOOD-v4.x/Vegetation_properties/cropgrpn_o_Global_03min.nc",
        "source": {
            "name": "LISFLOOD Vegetation Properties - Crop Group Number (other)",
            "author": "European Commission, Joint Research Centre (JRC)",
            "license": "CC BY 4.0",
            "url": "https://data.jrc.ec.europa.eu/dataset/f572c443-7466-4adf-87aa-c0847a169f23",
        },
    },
    "lisflood_leaf_area_index_forest": {
        "adapter": LISFLOOD(
            folder="lisflood",
            local_version=1,
            filename="laif.nc",
            cache="global",
        ),
        "url": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/LISFLOOD_static_and_parameter_maps_for_GloFAS/v1.1.1_OS-LISFLOOD-v4.x/Vegetation_properties/laif.nc",
        "source": {
            "name": "LISFLOOD Vegetation Properties - Leaf Area Index (forest)",
            "author": "European Commission, Joint Research Centre (JRC)",
            "license": "CC BY 4.0",
            "url": "https://data.jrc.ec.europa.eu/dataset/f572c443-7466-4adf-87aa-c0847a169f23",
        },
    },
    "lisflood_leaf_area_index_grassland_like": {
        "adapter": LISFLOOD(
            folder="lisflood",
            local_version=1,
            filename="laio.nc",
            cache="global",
        ),
        "url": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/LISFLOOD_static_and_parameter_maps_for_GloFAS/v1.1.1_OS-LISFLOOD-v4.x/Vegetation_properties/laio.nc",
        "source": {
            "name": "LISFLOOD Vegetation Properties - Leaf Area Index (other)",
            "author": "European Commission, Joint Research Centre (JRC)",
            "license": "CC BY 4.0",
            "url": "https://data.jrc.ec.europa.eu/dataset/f572c443-7466-4adf-87aa-c0847a169f23",
        },
    },
    "wokam": {
        "adapter": WOKAM(
            folder="wokam", filename="wokam.parquet", local_version=1, cache="global"
        ),
        "url": "https://download.bgr.de/bgr/grundwasser/whymap/shp/WHYMAP_WOKAM_v1.zip",
        "source": {
            "name": "World Karst Aquifer Map (WOKAM)",
            "author": "BGR, IAH, KIT, UNESCO",
            "year": "2017",
            "license": "BGR standard terms; attribution required",
            "url": "https://www.whymap.org/whymap/EN/Maps_Data/Wokam/wokam_node_en.html",
            "paper_doi": "10.1007/s10040-020-02139-5",
        },
    },
    "why_map": {
        "adapter": WhyMap(
            folder="why_map",
            local_version=1,
            filename="whymap.parquet",
            cache="global",
        ),
        "url": "https://download.bgr.de/bgr/grundwasser/whymap/shp/WHYMAP_GWR_v1.zip",
        "source": {
            "name": "WHYMAP",
            "author": "BGR (Federal Institute for Geosciences and Natural Resources)",
            "license": "CC BY-SA",
            "url": "https://www.whymap.org/whymap/EN/Maps_Data/Gwr/gwr_node_en.html",
        },
    },
    "fluxnet": {
        "adapter": Fluxnet(
            folder="fluxnet",
            local_version=1,
            filename="fluxnet_stations.geoparquet",
            cache="global",
        ),
        "url": "https://fluxnet.org/fluxnet-data-system/",
        "source": {
            "name": "FLUXNET",
            "author": "FLUXNET Shuttle",
            "license": "CC-BY-4.0",
            "url": "https://fluxnet.org/",
        },
    },
    "lowder_farm_size_distribution": {
        "adapter": Lowder(
            folder="lowder_farm_size_distribution",
            local_version=1,
            filename="lowder_farm_size_distribution.xlsx",
            cache="global",
        ),
        "url": "https://ars.els-cdn.com/content/image/1-s2.0-S0305750X15002703-mmc1.xlsx",
        "source": {
            "name": "The Number, Size, and Distribution of Farms, Smallholder Farms, and Family Farms Worldwide",
            "author": "Lowder et al. (2016)",
            "paper_doi": "10.1016/j.worlddev.2015.10.041",
            "license": "CC BY-NC-ND 4.0",
            "url": "https://doi.org/10.1016/j.worlddev.2015.10.041",
        },
    },
    "field_boundaries": {
        "adapter": FieldBoundaries(
            folder="field_boundaries",
            local_version=1,
            filename="field_boundaries.parquet",
            cache="global",
        ),
        "url": "https://zenodo.org/records/14229033/files/field_boundaries.parquet?download=1",
        "source": {
            "name": "EU field boundaries",
            "author": "Matej Batič (2024), Sinergise Solutions",
            "license": "CC BY-SA 4.0",
            "url": "https://medium.com/sentinel-hub/automatic-field-delineation-new-release-1c2938399f0",
        },
    },
    **{
        f"hrl_crop_types_{year}": {
            "adapter": WEkEOCopernicus(
                folder="hrl_crop_types",
                local_version=1,
                filename="tiles",
                cache="global",
                dataset_id="EO:EEA:DAT:HRL:CRL",
                default_query={
                    "productType": "Crop Types",
                    "resolution": "10m",
                    "itemsPerPage": 200,
                    "startIndex": 0,
                },
            ),
            "url": None,
            "source": {
                "name": "HRL crop types",
                "author": "Copernicus Land Monitoring Service",
                "license": "CC BY 4.0",
                "url": "https://land.copernicus.eu/en/products/high-resolution-layer-croplands/crop-types-2023-raster-10-m-europe-yearly",
            },
        }
        for year in ["2017", "2018", "2019", "2020", "2021", "2022", "2023"]
    },
    "gebco": {
        "adapter": GEBCO(
            folder="gebco",
            local_version=1,
            filename="gebco.zarr",
            cache="global",
        ),
        "url": "https://www.bodc.ac.uk/data/open_download/gebco/gebco_2024/geotiff/",
        "source": {
            "name": "GEBCO",
            "author": "GEBCO Bathymetric Compilation Group (2024)",
            "license": "https://www.gebco.net/data-products/gridded-bathymetry/terms-of-use",
            "url": "https://www.gebco.net/",
            "doi": "10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f",
            "paper_doi": "10.1002/2015EA000107",
        },
    },
    "aquastat": {
        "adapter": AQUASTAT(
            folder="aquastat",
            local_version=1,
            filename="aquastat.parquet",
            cache="global",
        ),
        "url": "https://storage.googleapis.com/810c63d8-3fde-4ecd-9882-14d62e3058be/static/sites/aquastat/bulk/bulk_eng(in).csv",
        "source": {
            "name": "AQUASTAT",
            "author": "FAO",
            "url": "https://data.apps.fao.org/aquastat",
            "license": "CC BY-NC- SA 3.0 IGO",
        },
    },
    "global_exposure_model": {
        "adapter": GlobalExposureModel(
            folder="global_exposure_model",
            local_version=1,
            filename="global_exposure_model_{}.csv",
            cache="global",
        ),
        "url": "https://github.com/gem/global_exposure_model",
        "source": {
            "name": "GEM Global Exposure Model",
            "author": "Global Earthquake Model (GEM) Foundation",
            "url": "https://github.com/gem/global_exposure_model",
        },
    },
    "gadm_28": {
        "adapter": GADM28(
            folder="gadm_28",
            local_version=1,
            filename="gadm_28.parquet",
            cache="global",
        ),
        "url": "https://geodata.ucdavis.edu/gadm/gadm2.8/gadm28_levels.shp.zip",
        "source": {
            "name": "GADM version 2.8",
            "author": "GADM",
            "version": "2.8",
            "license": "https://gadm.org/license.html",
        },
    },
    "flopros": {
        "adapter": FLOPROS(
            column="MerL_Riv",
            folder="flopros",
            local_version=1,
            filename="flopros.parquet",
            cache="global",
        ),
        "url": "https://nhess.copernicus.org/articles/16/1049/2016/nhess-16-1049-2016-supplement.zip",
        "source": {
            "name": "FLOPROS",
            "author": "Scussolini et al. (2016)",
            "license": "CC Attribution 3.0 License",
            "paper_doi": "doi:10.5194/nhess-16-1049-2016",
        },
    },
    "mirca2000_unit_grid": {
        "adapter": MIRCA2000(
            folder="mirca2000",
            local_version=1,
            filename="unit_code.asc",
            cache="global",
            target_member_suffix="unit_code.asc.gz",
        ),
        "url": "https://zenodo.org/records/7422506/files/unit_code_grid.zip?download=1",
        "source": {
            "name": "MIRCA2000 Unit Code Grid",
            "author": "Portmann et al. (2010)",
            "version": "1.1",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.7422506",
            "paper_doi": "10.1029/2008GB003435",
        },
    },
    "mirca2000_cropping_calendar_rainfed": {
        "adapter": MIRCA2000(
            folder="mirca2000",
            local_version=1,
            filename="cropping_calendar_rainfed.txt",
            cache="global",
            target_member_suffix="cropping_calendar_rainfed.txt.gz",
        ),
        "url": "https://zenodo.org/records/7422506/files/condensed_cropping_calendars.zip?download=1",
        "source": {
            "name": "MIRCA2000 Condensed Cropping Calendars (Rainfed)",
            "author": "Portmann et al. (2010)",
            "version": "1.1",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.7422506",
            "paper_doi": "10.1029/2008GB003435",
        },
    },
    "mirca2000_cropping_calendar_irrigated": {
        "adapter": MIRCA2000(
            folder="mirca2000",
            local_version=1,
            filename="cropping_calendar_irrigated.txt",
            cache="global",
            target_member_suffix="cropping_calendar_irrigated.txt.gz",
        ),
        "url": "https://zenodo.org/records/7422506/files/condensed_cropping_calendars.zip?download=1",
        "source": {
            "name": "MIRCA2000 Condensed Cropping Calendars (Irrigated)",
            "author": "Portmann et al. (2010)",
            "version": "1.1",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.7422506",
            "paper_doi": "10.1029/2008GB003435",
        },
    },
    "GRDC": {
        "adapter": GRDC(
            folder="grdc",
            local_version=1,
            filename="GRDC.zip",
            cache="global",
        ),
        "url": "https://portal.grdc.bafg.de/applications/public.html?publicuser=PublicUser#dataDownload/Stations",
        "source": {
            "name": "Global Runoff Data Centre",
            "author": "Global Runoff Data Centre",
            "license": "https://grdc.bafg.de/downloads/policy_guidelines.pdf",
        },
    },
    "GRDC_Caravan": {
        "adapter": GRDCCaravan(
            folder="grdc/caravan",
            local_version=1,
            filename="attributes_v0.6.parquet",
            cache="global",
        ),
        "url": "https://zenodo.org/records/15349031/files/GRDC_Caravan_extension_nc.zip?download=1",
        "source": {
            "name": "GRDC-Caravan catchment attributes",
            "author": "Färber et al. (2025)",
            "version": "0.6",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.15349031",
            "paper_doi": "10.5194/essd-17-4613-2025",
        },
    },
    "global_irrigation_area_groundwater": {
        "adapter": GMIA(
            folder="global_irrigation_area_groundwater",
            local_version=1,
            filename="global_irrigation_area_groundwater.asc",
            cache="global",
        ),
        "url": "https://firebasestorage.googleapis.com/v0/b/fao-aquastat.appspot.com/o/GIS%2Fgmia_v5_aeigw_pct_aei_asc.zip?alt=media",
        "source": {
            "name": "Global Map of Irrigation Areas",
            "author": "Siebert et al. (2010)",
            "paper_doi": "10.5194/hess-14-1863-2010",
            "license": "CC BY 4.0",
            "url": "https://www.fao.org/aquastat/en/geospatial-information/global-maps-irrigated-areas/latest-version/",
        },
    },
    "global_irrigation_area_surface_water": {
        "adapter": GMIA(
            folder="global_irrigation_area_surface_water",
            local_version=1,
            filename="global_irrigation_area_surface_water.asc",
            cache="global",
        ),
        "url": "https://firebasestorage.googleapis.com/v0/b/fao-aquastat.appspot.com/o/GIS%2Fgmia_v5_aeisw_pct_aei_asc.zip?alt=media",
        "source": {
            "name": "Global Map of Irrigation Areas",
            "author": "Siebert et al. (2010)",
            "paper_doi": "10.5194/hess-14-1863-2010",
            "license": "CC BY 4.0",
            "url": "https://www.fao.org/aquastat/en/geospatial-information/global-maps-irrigated-areas/latest-version/",
        },
    },
    "hydraulic_conductivity_globgm": {
        "adapter": GlobGM(
            folder="hydraulic_conductivity_globgm",
            local_version=1,
            filename="hydraulic_conductivity_globgm.nc",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/k_conductivity_aquifer_filled_30sec.nc",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "faostat_prices": {
        "adapter": FAOSTAT(
            folder="faostat_prices",
            local_version=1,
            filename="faostat_prices.parquet",
            cache="global",
        ),
        "url": "https://bulks-faostat.fao.org/production/Prices_E_All_Data.zip",
        "source": {
            "name": "FAOSTAT (Producer Prices)",
            "author": "FAO",
            "url": "https://www.fao.org/faostat/en/#data/PP",
            "license": "CC BY 4.0",
        },
    },
    "gcam_electricity_rates": {
        "adapter": GCAMElectricityRates(
            folder="gcam/electricity_rates",
            local_version=1,
            filename="GCAM_Electricity_Rates.csv",
            cache="global",
        ),
        "url": "https://raw.githubusercontent.com/JGCRI/superwell/main/inputs/GCAM_Electricity_Rates.csv",
        "source": {
            "name": "GCAM Electricity Rates",
            "author": "JGCRI",
            "url": "https://github.com/JGCRI/superwell",
            "license": "MIT",
        },
    },
    "specific_yield_aquifer_globgm": {
        "adapter": GlobGM(
            folder="specific_yield_aquifer_globgm",
            local_version=1,
            filename="specific_yield_aquifer_globgm.nc",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/specific_yield_aquifer_filled_30sec.nc",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "water_table_depth_globgm": {
        "adapter": GlobGM(
            folder="water_table_depth_globgm",
            local_version=1,
            filename="water_table_depth_globgm.tif",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/globgm-wtd-ss.tif",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "head_lower_layer_globgm": {
        "adapter": GlobGM(
            folder="head_lower_layer_globgm",
            local_version=1,
            filename="head_lower_layer_globgm.tif",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/globgm-heads-lower-layer-ss.tif",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "head_upper_layer_globgm": {
        "adapter": GlobGM(
            folder="head_upper_layer_globgm",
            local_version=1,
            filename="head_upper_layer_globgm.tif",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/globgm-heads-upper-layer-ss.tif",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/output/version_1.0/steady-state/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "thickness_confining_layer_globgm": {
        "adapter": GlobGM(
            folder="thickness_confining_layer_globgm",
            local_version=1,
            filename="thickness_confining_layer_globgm.nc",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/confining_layer_thickness_version_2016_remapbil_to_30sec.nc",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "total_groundwater_thickness_globgm": {
        "adapter": GlobGM(
            folder="total_groundwater_thickness_globgm",
            local_version=1,
            filename="total_groundwater_thickness_globgm.nc",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/thickness_05min_remapbil_to_30sec_filled_with_pcr_correct_lat.nc",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "dem_globgm": {
        "adapter": GlobGMDEM(
            folder="dem_globgm",
            local_version=1,
            filename="dem_globgm.nc",
            cache="global",
        ),
        "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/topography_parameters_30sec_february_2021_global_covered_with_zero.nc",
        "source": {
            "url": "https://geo.public.data.uu.nl/vault-globgm/research-globgm%5B1669042611%5D/original/input/version_1.0/",
            "author": "Verkaik et al. (2024)",
            "paper_doi": "10.5194/gmd-17-275-2024",
            "license": "CC BY 4.0",
        },
    },
    "GDL_regions_v4": {
        "adapter": GlobalDataLabShapefile(
            folder="global_data_lab",
            local_version=1,
            filename="gdl_regions_v4.parquet",
            cache="global",
        ),
        "url": "https://globaldatalab.org/mygdl/downloads/shapefiles/",
        "source": {
            "name": "Global Data Lab",
            "author": "Radboud University",
            "license": "https://globaldatalab.org/termsofuse/",
            "url": "https://globaldatalab.org/mygdl/downloads/shapefiles/",
        },
    },
    "global_preferences_survey_country": {
        "adapter": GlobalPreferencesSurvey(
            zip_filename="GPS_dataset_country_level.zip",
            zip_member_path="country.dta",
            folder="global_preferences_survey_country",
            local_version=1,
            filename="country.csv",
            cache="global",
        ),
        "url": "https://gps.econ.uni-bonn.de/downloads#dataset",
        "source": {
            "name": "Global Preferences Survey - Country Level",
            "author": "Falk et al. (2018)",
            "paper_doi": "10.1093/qje/qjy013",
            "license": "CC BY-NC-SA 4.0",
            "url": "https://gps.econ.uni-bonn.de/downloads#dataset",
        },
    },
    "global_preferences_survey_individual": {
        "adapter": GlobalPreferencesSurvey(
            zip_filename="GPS_dataset_individual_level.zip",
            zip_member_path="individual_new.dta",
            folder="global_preferences_survey_individual",
            local_version=1,
            filename="individual_new.csv",
            cache="global",
        ),
        "url": "https://gps.econ.uni-bonn.de/downloads#dataset",
        "source": {
            "name": "Global Preferences Survey - Individual Level",
            "author": "Falk et al. (2018)",
            "paper_doi": "10.1093/qje/qjy013",
            "license": "CC BY-NC-SA 4.0",
            "url": "https://gps.econ.uni-bonn.de/downloads#dataset",
        },
    },
    "wb_inflation_rate": {
        "adapter": WorldBankData(
            folder="world_bank_inflation_rate",
            local_version=1,
            filename="wb_inflation_rate.csv",
            cache="global",
        ),
        "url": "https://api.worldbank.org/v2/en/indicator/FP.CPI.TOTL.ZG?downloadformat=csv",
        "source": {
            "name": "World Bank Inflation Data",
            "author": "The World Bank",
            "license": "CC BY 4.0",
        },
    },
    "world_bank_price_ratio": {
        "adapter": WorldBankData(
            folder="world_bank_price_ratio",
            local_version=1,
            filename="world_bank_price_ratio.csv",
            cache="global",
        ),
        "url": "https://api.worldbank.org/v2/en/indicator/PA.NUS.PPPC.RF?downloadformat=csv",
        "source": {
            "name": "Official exchange rate (LCU per US$, period average)",
            "author": "The World Bank",
            "license": "CC BY 4.0",
            "url": "https://data.worldbank.org/indicator/PA.NUS.PPPC.RF",
        },
    },
    "world_bank_LCU_per_USD": {
        "adapter": WorldBankData(
            folder="world_bank_LCU_per_USD",
            local_version=1,
            filename="world_bank_LCU_per_USD.csv",
            cache="global",
        ),
        "url": "https://api.worldbank.org/v2/en/indicator/PA.NUS.FCRF?downloadformat=csv",
        "source": {
            "name": "World Bank Local Currency Unit per US Dollar Data",
            "author": "The World Bank",
            "license": "CC BY 4.0",
            "url": "https://data.worldbank.org/indicator/PA.NUS.FCRF",
        },
    },
    "un_hdi": {
        "adapter": HumanDevelopmentIndex(
            folder="un_hdi",
            local_version=1,
            filename="un_hdi.csv",
            cache="global",
        ),
        "url": "https://ourworldindata.org/grapher/human-development-index.csv?v=1&csvType=full&useColumnShortNames=true",
        "source": {
            "name": "Human Development Index",
            "author": "UNDP / Our World In Data",
            "license": "CC BY 3.0 IGO",
            "url": "https://ourworldindata.org/grapher/human-development-index",
            "original_source_url": "https://hdr.undp.org",
        },
    },
    "oecd_idd": {
        "adapter": OECD(
            folder="oecd_idd",
            local_version=1,
            filename="oecd_idd.csv",
            cache="global",
        ),
        "url": "https://sdmx.oecd.org/public/rest/data/OECD.WISE.INE,DSD_WISE_IDD@DF_IDD,1.0/.A.INC_DISP.MEDIAN+MEAN.XDC_HH_EQ._T.METH2012.D_CUR.?startPeriod=2010&dimensionAtObservation=AllDimensions&format=csvfilewithlabels",
        "source": {
            "name": "OECD Income Distribution Database",
            "author": "OECD",
            "license": "CC BY 4.0",
            "url": "https://data-explorer.oecd.org/vis?fs[0]=Topic%2C1%7CSociety%23SOC%23%7CInequality%23SOC_INE%23&pg=0&fc=Topic&bp=true&snb=2&df[ds]=dsDisseminateFinalDMZ&df[id]=DSD_WISE_IDD%40DF_IDD&df[ag]=OECD.WISE.INE&df[vs]=1.0&pd=2010%2C&dq=.A.INC_DISP.MEDIAN%2BMEAN.XDC_HH_EQ._T.METH2012.D_CUR.&to[TIME_PERIOD]=false&vw=ov",
        },
    },
    "cmip6": {
        "adapter": CMIP6(
            folder="cmip6",
            local_version=1,
            filename="cmip6_combined_deltas.zarr",
            cache="local",
        ),
        "url": "https://cds.climate.copernicus.eu/datasets/projections-cmip6?tab=download",
        "source": {
            "name": "CMIP6",
            "author": "CMIP6 Modeling Groups",
            "license": "“Creative Commons Attribution-ShareAlike 4.0 International License (https://creativecommons.org/licenses/).”",
            "url": "https://cds.climate.copernicus.eu/datasets/projections-cmip6?tab=overview",
        },
    },
    "coast_rp": {
        "adapter": CoastRP(
            folder="coast_rp",
            local_version=1,
            filename="COAST-RP.pkl",
            cache="global",
        ),
        "url": "https://raw.githubusercontent.com/jobdullaart/HGRAPHER/refs/tags/v0.1/COAST-RP.pkl",
        "source": {
            "name": "COAST-RP",
            "author": "Dullaart et al. (2023)",
            "license": "Other (Open)",
            "url": "https://zenodo.org/records/7912730",
        },
    },
    "esa_cci_land_cover_pft_2020": {
        "adapter": ESACCILandCoverPFT(
            folder="esa_cci_land_cover_pft",
            local_version=1,
            filename="esa_cci_land_cover_pft_2020.nc",
            cache="global",
        ),
        "url": "https://dap.ceda.ac.uk/neodc/esacci/land_cover/data/pft/v2.0.8/ESACCI-LC-L4-PFT-Map-300m-P1Y-2020-v2.0.8.nc",
        "source": {
            "name": "ESA CCI Land Cover plant functional types (PFT) v2.0.8",
            "author": "Harper et al. (2023)",
            "version": "2.0.8, 2020",
            "license": "CC BY 4.0",
            "url": "https://catalogue.ceda.ac.uk/uuid/26a0f46c95ee4c29b5c650b129aab788",
            "paper_doi": "10.5194/essd-15-1465-2023",
        },
    },
    "esa_worldcover_2021": {
        "adapter": ESAWorldCover(),
        "url": "https://esa-worldcover.org/en",
        "source": {
            "name": "ESA WorldCover",
            "author": "Zanaga et al. (2022), European Space Agency (ESA)",
            "version": "v200",
            "license": "CC BY 4.0",
            "doi": "10.5281/zenodo.7254221",
        },
    },
    "hydrolakes": {
        "adapter": HydroLakes(
            folder="hydrolakes",
            local_version=1,
            filename="hydrolakes.parquet",
            cache="global",
        ),
        "url": "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_polys_v10.gdb.zip",
        "source": {
            "name": "HydroLAKES",
            "author": "Messager et al. (2016)",
            "version": "1.0",
            "license": "CC BY 4.0",
            "paper_doi": "10.1038/ncomms13603",
        },
    },
    "GADM_level0": {
        "adapter": GADM(
            level=0,
            folder="gadm_level0",
            local_version=1,
            filename="gadm_level0.parquet",
            cache="global",
        ),
        "url": "https://geodata.ucdavis.edu/gadm/gadm4.1/gadm_410-levels.zip",
        "source": {
            "name": "GADM",
            "author": "GADM",
            "version": "4.1",
            "license": "https://gadm.org/license.html",
        },
    },
    "GADM_level1": {
        "adapter": GADM(
            level=1,
            folder="gadm_level1",
            local_version=1,
            filename="gadm_level1.parquet",
            cache="global",
        ),
        "url": "https://geodata.ucdavis.edu/gadm/gadm4.1/gadm_410-levels.zip",
        "source": {
            "name": "GADM",
            "author": "GADM",
            "version": "4.1",
            "license": "https://gadm.org/license.html",
        },
    },
    "GlobalSoilRegolithSediment": {
        "adapter": GlobalSoilRegolithSediment(
            folder="global_soil_regolith_sediment",
            local_version=1,
            filename="global_soil_regolith_sediment.zarr",
            cache="global",
        ),
        "url": "https://cmr.earthdata.nasa.gov/search/concepts/C2216864025-ORNL_CLOUD.html",
        "source": {
            "name": "Global 1-km Gridded Thickness of Soil, Regolith, and Sedimentary Deposit Layers",
            "author": "Pelletier et al. (2016)",
            "version": "1",
            "license": "CC0",
            "url": "https://doi.org/10.3334/ORNLDAAC/1304",
            "paper_doi": "10.1002/2015MS000526",
        },
    },
    "merit_basins_catchments": {
        "adapter": MeritBasinsCatchments(
            folder="merit_basins_catchments",
            local_version=1,
            filename="merit_basins_catchments.parquet",
            cache="global",
        ),
        "url": "https://drive.google.com/uc?export=download&id={FILE_ID}",
        "source": {
            "name": "MERIT Basins",
            "author": "Lin et al.",
            "version": "v0.7",
            "license": "CC BY-NC-SA 4.0",
        },
    },
    "merit_hydro_dir": {
        "adapter": MeritHydroDir(
            folder="merit_hydro_dir",
            local_version=1,
            filename="tiles",
            cache="global",
        ),
        "url": "https://global-hydrodynamics.github.io/MERIT_Hydro/",
        "source": {
            "name": "MERIT Hydro",
            "author": "Yamazaki et al. (2019)",
            "version": "2019",
            "license": "CC BY-NC 4.0 or ODbL 1.0",
            "paper_doi": "10.1029/2019WR024873",
        },
    },
    "merit_hydro_elv": {
        "adapter": MeritHydroElv(
            folder="merit_hydro_elv",
            local_version=1,
            filename="tiles",
            cache="global",
        ),
        "url": "https://global-hydrodynamics.github.io/MERIT_Hydro/",
        "source": {
            "name": "MERIT Hydro",
            "author": "Yamazaki et al. (2019)",
            "version": "2019",
            "license": "CC BY-NC 4.0 or ODbL 1.0",
            "paper_doi": "10.1029/2019WR024873",
        },
    },
    "geul_flood_damage_model": {
        "adapter": GeulFloodDamageModel(
            folder=None,
            local_version=None,
            filename=None,
            cache=None,
        ),
        "url": None,  # No direct URL available for local damage functions
        "source": {
            "name": "Flood Depth-Damage Functions for the Geul River Basin",
            "author": "Endendijk et al. (2023)",
            "version": "1.0",
            "license": "CC BY 4.0",
            "doi": "https://doi.org/10.1029/2022WR034192",
        },
    },
    "global_flood_damage_model": {
        "adapter": GlobalFloodDamageModel(
            folder="global_flood_damage_model",
            local_version=1,
            filename="huizinga2017.xlsx",
            cache="global",
        ),
        "url": "https://publications.jrc.ec.europa.eu/repository/bitstream/JRC105688/copy_of_global_flood_depth-damage_functions__30102017.xlsx",
        "source": {
            "name": "Global Flood Depth-Damage Functions",
            "author": "Huizinga et al. (2017)",
            "version": "1.0",
            "license": "CC BY 4.0",
        },
    },
    "delta_dtm": {
        "adapter": DeltaDTM(
            folder="deltadtm",
            local_version=1,
            filename="{}.zip",
            cache="global",
        ),
        "url": "https://data.4tu.nl/datasets/1da2e70f-6c4d-4b03-86bd-b53e789cc629",
        "source": {
            "name": "Delta DTM",
            "author": "Pronk et al. (2024)",
            "version": "1-1",
            "license": "CC BY 4.0",
            "url": "https://data.4tu.nl/datasets/1da2e70f-6c4d-4b03-86bd-b53e789cc629",
            "paper_doi": "https://doi.org/10.1038/s41597-024-03091-9",
        },
    },
    "fabdem": {
        "adapter": Fabdem(
            folder="fabdem",
            local_version=2,
            filename="placeholder.txt",
            cache="global",
        ),
        "url": "https://huggingface.co/buckets/links-ads/fabdem/resolve/collection.json",
        "source": {
            "name": "FABDEM",
            "author": "Hawker et al. (2022)",
            "version": "1-2",
            "license": "CC BY-NC-SA 4.0",
            "url": "https://huggingface.co/datasets/links-ads/fabdem-v12",
            "paper_doi": "10.1088/1748-9326/ac4d4f",
        },
    },
    "fathomdem": {
        "adapter": FathomDem(
            folder="fathomdem",
            local_version=1,
            filename="placeholder.txt",
            cache="global",
        ),
        "url": "https://doi.org/10.5281/zenodo.14511570",
        "source": {
            "name": "FathomDEM",
            "author": "Uhe et al. (2025)",
            "version": "1-0",
            "license": "CC BY-NC-SA 4.0",
            "url": "https://zenodo.org/records/14511570",
            "doi": "10.5281/zenodo.14511570",
            "paper_doi": "10.1088/1748-9326/ada972",
            "americas_url": "https://zenodo.org/records/14523356",
        },
    },
    "global_ocean_mean_dynamic_topography": {
        "adapter": GlobalOceanMeanDynamicTopography(
            folder="global_ocean_mean_dynamic_topography",
            local_version=1,
            filename="global_ocean_mean_dynamic_topography.nc",
            cache="global",
        ),
        "url": "https://data.marine.copernicus.eu/product/SEALEVEL_GLO_PHY_MDT_008_063/description",
        "source": {
            "name": "Global Ocean Mean Dynamic Topography",
            "author": "Copernicus Marine Service",
            "license": "Copernicus Marine Service licence",
            "url": "https://data.marine.copernicus.eu/product/SEALEVEL_GLO_PHY_MDT_008_063/description",
            "doi": "10.48670/moi-00150",
        },
    },
    "gtsm_timeseries": {
        "adapter": GTSM_timeseries(
            folder="gtsm",
            local_version=2,
            filename="placeholder.zip",
            cache="global",
        ),
        "url": "https://cds.climate.copernicus.eu/datasets/sis-water-level-change-timeseries-cmip6?tab=download",
        "source": {
            "name": "Global Tide and Storm Surge Model (GTSM)",
            "author": "Muis et al. (2023)",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.24381/cds.a6d42d60",
            "paper_doi": "10.1029/2023EF003479",
        },
    },
    "gtsm": {
        "adapter": GTSM(
            folder="gtsm_mean_sea_level",
            local_version=1,
            filename="gtsm_mean_sea_level.zip",
            cache="global",
        ),
        "url": "https://cds.climate.copernicus.eu/datasets/sis-water-level-change-timeseries-cmip6?tab=download",
        "source": {
            "name": "Global Tide and Storm Surge Model (GTSM)",
            "author": "Muis et al. (2023)",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.24381/cds.a6d42d60",
            "paper_doi": "10.1029/2023EF003479",
        },
    },
    "merit_basins_rivers": {
        "adapter": MeritBasinsRivers(
            folder="merit_basins_rivers",
            local_version=1,
            filename="merit_basins_rivers.parquet",
            cache="global",
        ),
        "url": "https://drive.google.com/uc?export=download&id={FILE_ID}",
        "source": {
            "name": "MERIT Basins",
            "author": "Lin et al.",
            "version": "v0.7",
            "license": "CC BY-NC-SA 4.0",
        },
    },
    "hwsd2": {
        "adapter": HWSD2(
            folder="hwsd2",
            local_version=1,
            filename="poorly_drained_share.parquet",
            cache="global",
        ),
        "url": "https://s3.eu-west-1.amazonaws.com/data.gaezdev.aws.fao.org/HWSD/",
        "source": {
            "name": "Harmonized World Soil Database v2.0",
            "author": "FAO and IIASA (2023)",
            "version": "2.0",
            "license": "CC BY-NC-SA 3.0 IGO",
            "url": "https://gaez.fao.org/pages/hwsd",
            "paper_doi": "10.4060/cc3823en",
        },
    },
    "glhymps": {
        "adapter": GLHYMPS(
            folder="glhymps",
            local_version=1,
            filename="GLHYMPS.gdb",
            cache="global",
        ),
        "url": "https://borealisdata.ca/api/access/datafile/72026",
        "source": {
            "name": "GLHYMPS 1.0: GLobal HYdrogeology MaPS of permeability and porosity",
            "author": "Gleeson et al. (2014)",
            "version": "1.0",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5683/SP2/DLGXYO",
            "paper_doi": "10.1002/2014GL059856",
        },
    },
    "koppen_geiger": {
        "adapter": KoppenGeiger(
            folder="koppen_geiger_beck2018",
            local_version=1,
            filename="Beck_KG_V1_present_0p0083.tif",
            cache="global",
        ),
        "url": "https://ndownloader.figshare.com/files/12407516",
        "source": {
            "name": "Present and future Köppen-Geiger climate classification maps at 1-km resolution",
            "author": "Beck et al. (2018)",
            "version": "V1 (present day, 1980-2016)",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.6084/m9.figshare.6396959",
            "paper_doi": "10.1038/sdata.2018.214",
        },
    },
    "sword": {
        "adapter": Sword(
            folder="sword_v17b",
            local_version=1,
            filename="sword.gpkg",
            cache="global",
            version="v17b",
        ),
        "url": "https://zenodo.org/records/15299138/files/SWORD_v17b_gpkg.zip",
        "source": {
            "name": "SWORD",
            "version": "v17b",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.15299138",
        },
    },
    "open_building_map": {
        "adapter": OpenBuildingMap(
            folder="open_building_map",
            local_version=2,
            filename="placeholder.txt",
            cache="global",
        ),
        "url": "https://datapub.gfz.de/download/10.5880.GFZ.LKUT.2025.002-Caweb/2025-002_Oostwegel-et-al_data/",
        "source": {
            "name": "OpenBuildingMap",
            "author": "Oostwegel et al. (2025)",
            "version": "1",
            "license": "ODbL 1.0",
            "url": "https://doi.org/10.5880/GFZ.LKUT.2025.002",
            "doi": "10.5880/GFZ.LKUT.2025.002",
        },
    },
    "open_street_map": {
        "adapter": OpenStreetMap(),
        "url": "https://osm.download.movisda.io",
        "source": {
            "name": "OpenStreetMap",
            "author": "OpenStreetMap contributors",
            "license": "ODbL 1.0",
            "url": "https://www.openstreetmap.org/copyright",
        },
    },
    "open_street_map_coastlines": {
        "adapter": OpenStreetMapCoastlines(
            folder="open_street_map_coastlines",
            local_version=1,
            filename="open_street_map_coastlines.zip",
            cache="global",
        ),
        "url": "https://osmdata.openstreetmap.de/download/coastlines-split-4326.zip",
        "source": {
            "name": "OpenStreetMap Coastlines",
            "author": "OpenStreetMap contributors",
            "license": "ODbL 1.0",
            "url": "https://www.openstreetmap.org/copyright",
        },
    },
    "open_street_map_land_polygons": {
        "adapter": OpenStreetMapLandPolygons(
            folder="open_street_map_land_polygons",
            local_version=1,
            filename="open_street_map_land_polygons.zip",
            cache="global",
        ),
        "url": "https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip",
        "source": {
            "name": "OpenStreetMap Land Polygons",
            "author": "OpenStreetMap contributors",
            "license": "ODbL 1.0",
            "url": "https://www.openstreetmap.org/copyright",
        },
    },
    "grow": {
        "adapter": GROW(
            folder="grow",
            local_version=1,
            filename="grow_attributes.geoparquet",
            cache="global",
        ),
        "url": "https://zenodo.org/records/15149480/files/data.zip",
        "source": {
            "name": "GROW",
            "author": "Bäthge et al. (2026)",
            "license": "CC BY-NC-SA 4.0",
            "url": "https://doi.org/10.5281/zenodo.15149480",
            "paper_doi": "10.5281/zenodo.15149480",
        },
    },
    "worldfloodsv2": {
        "adapter": WorldFloodsV2(
            folder="worldfloodsv2",
            local_version=2,
            filename="flood_maps.geoparquet",
            cache="global",
        ),
        "url": "isp-uv-es/WorldFloodsv2",
        "source": {
            "name": "WorldFloodsV2",
            "author": "Portalés-Julià et al. (2023)",
            "license": "CC BY-NC 4.0",
            "url": "https://huggingface.co/datasets/isp-uv-es/WorldFloodsv2",
            "paper_doi": "10.1038/s41598-023-47595-7",
        },
    },
    "glopop-sg": {
        "adapter": GLOPOP_SG(
            folder="glopop_sg",
            local_version=3,  # this is the third version of the dataset on Zenodo
            filename="placeholder",
            cache="global",
        ),
        "url": "https://zenodo.org/records/17076088/files/GLOPOP-SG(update).zip?download=1",
        "source": {
            "name": "GLOPOP-SG",
            "author": "M.J. Ton et al. (2025)",
            "license": "CC BY 4.0",
            "url": "https://doi.org/10.5281/zenodo.17076088",
            "paper_doi": "10.5281/zenodo.17076088",
        },
    },
    **{
        f"cwatm_industry_water_demand_{scenario}_year": {
            "adapter": CWATMIndustryWaterDemand(
                folder="cwatm_water_demand",
                filename=f"{scenario}_ind_year_millionm3_5min.nc",
                local_version=1,
                cache="global",
            ),
            "url": None,
            "source": {
                "name": f"CWATM Industry Water Demand {scenario}",
                "author": "Burek et al. (2016)",
                "license": "CC BY 3.0",
                "url": "https://doi.org/10.5194/gmd-9-175-2016",
            },
        }
        for scenario in ["historical", "ssp1", "ssp2", "ssp3", "ssp5"]
    },
    **{
        f"cwatm_livestock_water_demand_{scenario}_year": {
            "adapter": CWATMLivestockWaterDemand(
                folder="cwatm_water_demand",
                filename=f"{scenario}_liv_year_millionm3_5min.nc",
                local_version=1,
                cache="global",
            ),
            "url": None,
            "source": {
                "name": f"CWATM Livestock Water Demand {scenario}",
                "author": "Burek et al. (2016)",
                "license": "CC BY 3.0",
                "url": "https://doi.org/10.5194/gmd-9-175-2016",
            },
        }
        for scenario in ["historical", "ssp1", "ssp2", "ssp3", "ssp5"]
    },
    **{
        f"mirca_os_cropping_area_{year}_{resolution}_{crop}_{irrigation}": {
            "adapter": MIRCAOSHarvestedGrids(
                folder="mirca_os",
                filename=f"Annual Harvested Area Grids/{year}/{resolution}/MIRCA-OS_{crop}_{year}_{irrigation}.tif",
                local_version=1,
                cache="global",
            ),
            "url": "https://www.hydroshare.org/resource/60a890eb841c460192c03bb590687145/data/contents/Annual%20Harvested%20Area%20Grids/Annual_Harvested_Area_Grids.rar",
            "source": {
                "name": "MIRCA-OS",
                "author": "Kebede et al. (2024)",
                "license": "CC BY 4.0",
                "url": "https://doi.org/10.4211/hs.60a890eb841c460192c03bb590687145",
            },
        }
        for year in ["2000", "2005", "2010", "2015"]
        for resolution in ["5-arcminute", "30-arcminute"]
        for crop in [
            "Wheat",
            "Maize",
            "Rice",
            "Barley",
            "Rye",
            "Millet",
            "Sorghum",
            "Soybeans",
            "Sunflower",
            "Potatoes",
            "Cassava",
            "Sugar_cane",
            "Sugar_beet",
            "Oil_palm",
            "Rapeseed",
            "Groundnuts",
            "Others_perennial",
            "Fodder",
            "Others_annual",
            "Cocoa",
            "Coffee",
            "Cotton",
            "Pulses",
        ]
        for irrigation in ["ir", "rf"]
    },
    **{
        f"mirca_os_crop_calendar_{year}_{irrigation}": {
            "adapter": MIRCAOSCropCalendar(
                folder="mirca_os",
                filename=f"Crop Calendar/MIRCA-OS_{year}_{irrigation}.csv",
                local_version=1,
                cache="global",
            ),
            "url": "https://www.hydroshare.org/resource/60a890eb841c460192c03bb590687145/data/contents/Crop%20Calendar",
            "source": {
                "name": "MIRCA-OS Crop Calendar",
                "author": "Kebede et al. (2024)",
                "license": "CC BY 4.0",
                "url": "https://doi.org/10.4211/hs.60a890eb841c460192c03bb590687145",
            },
        }
        for year in ["2000", "2005", "2010", "2015"]
        for irrigation in ["ir", "rf"]
    },
    **{
        f"mirca_os_admin_boundaries_{year}": {
            "adapter": MIRCAOSAdminBoundaries(
                folder="mirca_os",
                filename=f"Admin Boundaries/MIRCAOS_{year}_Admin_v1.shp",
                local_version=1,
                cache="global",
            ),
            "url": "https://www.hydroshare.org/resource/e4582ca0042148338bb5e0148b749ed6/",
            "source": {
                "name": "MIRCA-OS Admin Boundaries",
                "author": "Kebede et al. (2024)",
                "license": "CC BY 4.0",
                "url": "https://www.hydroshare.org/resource/e4582ca0042148338bb5e0148b749ed6/",
            },
        }
        for year in ["2000", "2005", "2010", "2015"]
    },
}


class DataCatalog:
    """The GEB data catalog for accessing predefined datasets."""

    def __init__(self, logger: logging.Logger) -> None:
        """Initialize the data catalog with predefined entries."""
        self.catalog = data_catalog
        for name, entry in self.catalog.items():
            adapter = entry["adapter"]
            adapter.logger = logger

    def fetch(self, name: str, *args: Any, **kwargs: Any) -> Adapter:
        """Get a data catalog entry by name.

        Args:
            name: The name of the data entry to retrieve.
            *args: Additional positional arguments to pass to the fetcher.
            **kwargs: Additional keyword arguments to pass to the fetcher.

        Returns:
            The data catalog entry as a dictionary.
        """
        adapter = self.catalog[name]["adapter"].fetch(
            url=self.catalog[name]["url"],
            *args,
            **kwargs,
        )
        self._share_global_cache(self.catalog[name]["adapter"])
        return adapter

    def _share_global_cache(self, adapter: Adapter) -> None:
        """Make the data of an adapter in the global cache accessible to other users.

        Only applies when the GEB_SHARE_GLOBAL_CACHE environment variable is "true"
        and the adapter uses the global cache. The local cache is never changed.

        Args:
            adapter: The adapter whose data should be shared.
        """
        if os.getenv("GEB_SHARE_GLOBAL_CACHE", "false").lower() != "true":
            return
        if adapter.cache != "global":
            return
        # the dataset folder itself is created by Adapter.root and may be new
        apply_shared_permissions(adapter.root.parent, recursive=False)
        apply_shared_permissions(adapter.root)

    def size(self, name: str | None = None, format: str | None = "GB") -> int | str:
        """Calculate the total size on disk for specified data entries.

        The size of an entry is the size of all files in its root folder, so
        folder datasets (zarr, tiles, geodatabases) and files besides the main
        file are counted. Entries that share a root folder are counted once.

        Args:
            name: Name of the data entry to check. If None, calculates for all entries.
            format: Optional unit to format the size ('KB', 'MB', 'GB', 'TB'). If None, returns size in bytes as int.

        Returns:
            Total size in bytes as int if format is None, otherwise a formatted string with the specified unit.

        Raises:
            ValueError: If format is not one of 'KB', 'MB', 'GB', 'TB'.
        """
        valid_formats = {"KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
        if format is not None and format not in valid_formats:
            raise ValueError(
                f"Invalid format '{format}'. Must be one of {list(valid_formats.keys())}."
            )

        if name is None:
            names: list[str] = list(self.catalog.keys())
        else:
            names: list[str] = [name]

        roots: set[Path] = set()
        for name in names:
            adapter = self.catalog[name]["adapter"]
            if adapter.cache is None or adapter.folder is None:
                continue
            roots.add(adapter.root_path.resolve())

        total_size: int = 0
        for root in roots:
            if not root.exists():
                continue
            for dirpath, _, filenames in os.walk(root):
                for filename in filenames:
                    file_path = Path(dirpath) / filename
                    if not file_path.is_symlink():
                        total_size += file_path.stat().st_size

        if format is None:
            return total_size
        return f"{total_size / valid_formats[format]:.2f} {format}"

    def print_licenses(self, name: str | None = None) -> None:
        """Print the licence information for specified data entries.

        Entries with the same dataset name and licence are printed once.

        Args:
            name: Name of the data entry to check. If None, prints for all entries.
        """
        if name is None:
            names: list[str] = list(self.catalog.keys())
        else:
            names: list[str] = [name]

        license_data: list[tuple[str, str]] = []
        for name in names:
            source = self.catalog[name].get("source", {})
            row = (source.get("name", name), source.get("license", "N/A"))
            if row not in license_data:
                license_data.append(row)

        name_width: int = max(len(row[0]) for row in license_data) + 2
        print(f"{'Name':<{name_width}}License")
        print("-" * (name_width + 40))
        for dataset_name, license_info in license_data:
            print(f"{dataset_name:<{name_width}}{license_info}")

    def fetch_global(self) -> None:
        """Fetch all data entries with global cache setting.

        Entries whose fetch needs region- or period-specific arguments (for
        example bounds, a mask or dates) cannot be fetched without a model and
        are skipped; they are fetched when a model is built.
        """
        skipped: list[str] = []
        for name, entry in self.catalog.items():
            adapter = entry["adapter"]
            if adapter.cache != "global":
                continue
            parameters = inspect.signature(adapter.fetch).parameters.values()
            if any(
                parameter.name != "url"
                and parameter.default is inspect.Parameter.empty
                and parameter.kind
                not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for parameter in parameters
            ):
                skipped.append(name)
                continue
            if not adapter.is_ready:
                print(f"Fetching {name}...")
                adapter.fetch(url=entry["url"])
                self._share_global_cache(adapter)
                print(f"Fetched {name} to {adapter.path}")

        if skipped:
            print(
                "Skipped entries that need region- or period-specific arguments "
                "(fetched during model build): " + ", ".join(skipped)
            )
        print("All global data fetched, catalog size:", self.size(format="GB"))
